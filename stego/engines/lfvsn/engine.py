"""Движок LF-VSN: нейросетевое сокрытие видео/изображения внутри видео (CVPR 2023).

В отличие от LSB это НЕ bit-exact: секрет восстанавливается обратимой сетью приближённо
(высокий PSNR, но не байт-в-байт), поэтому формат payload STG1/crc32 здесь не применяется —
движок работает напрямую с кадрами. Секрет — видеоролик или изображение, а не произвольные байты.

Модуль намеренно НЕ импортирует torch на уровне файла (и в __init__): регистрация в реестре
не должна тянуть тяжёлую зависимость. torch и вендоренная сеть подгружаются лениво внутри
pack/extract — так же, как `import av` внутри функций media/video.py.
"""

import io
import tempfile
from contextlib import ExitStack, closing
from fractions import Fraction
from itertools import islice
from pathlib import Path

import numpy as np

from stego.core.engine import StegoEngine
from stego.core.exceptions import ContainerError
from stego.core.registry import register
from stego.core.types import CapacityInfo, Secret
from stego.media import video

_VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm"}


@register
class LFVSNVideoEngine(StegoEngine):
    id = 2
    name = "lfvsn"
    display_name = "LF-VSN"

    def capacity(self, container: str | Path, *, num_video: int = 1, **_) -> CapacityInfo:
        info = video.probe(container)
        usable = info.width * info.height * 3 * info.frames * num_video
        return CapacityInfo(
            total_bytes=usable,
            overhead_bytes=0,
            usable_bytes=usable,
            details={
                "width": info.width,
                "height": info.height,
                "frames": info.frames,
                "fps": info.fps,
                "num_video": num_video,
                "note": "нейросеть: восстановление приблизительное (не bit-exact)",
            },
        )

    def pack(
        self,
        container,
        secret: Secret | list[Secret],
        output,
        *,
        num_video: int = 1,
        device: str = "auto",
        weights_path=None,
        progress=None,
        **_,
    ) -> None:
        if Path(container).resolve() == Path(output).resolve():
            raise ContainerError("выходной файл должен отличаться от исходного контейнера")
        from stego.engines.lfvsn.device import resolve_device

        dev = resolve_device(device)  # проверит torch/устройство до тяжёлого импорта runner
        from stego.engines.lfvsn import runner

        secrets = list(secret) if isinstance(secret, (list, tuple)) else [secret]
        if len(secrets) > 1:
            # Многовидео-режим: сеть LF-VSN прячет num_video роликов в один контейнер.
            if num_video == 1:
                num_video = len(secrets)
            elif num_video != len(secrets):
                raise ContainerError(
                    f"число секретов ({len(secrets)}) не совпадает с num_video ({num_video})"
                )
        info = video.probe(container)
        fps = Fraction(info.fps).limit_denominator(1_000_000)
        with ExitStack() as stack:
            cover = stack.enter_context(closing(video.iter_frames(container)))
            sources = [
                stack.enter_context(closing(self._iter_secret_frames(s, (info.width, info.height))))
                for s in secrets
            ]
            if all(not self._is_video(s) for s in secrets):
                # Изображения встраиваются в один кадр. Остальной ролик остаётся сжатым,
                # а RGB-кадр с секретом хранится отдельной дорожкой.
                if progress:
                    progress(0, 1)
                stego = runner.iter_hide(
                    islice(cover, 2),
                    [islice(source, 2) for source in sources],
                    device=dev,
                    num_video=num_video,
                    weights_path=weights_path,
                )
                frame = next(stego)
                stego.close()
                video.write_stego_container(container, output, (frame,), fps, method="lfvsn-image")
                if progress:
                    progress(1, 1)
                return
            stego = runner.iter_hide(
                cover,
                [islice(source, info.frames) for source in sources],
                num_video=num_video,
                device=dev,
                weights_path=weights_path,
                progress=progress,
                total=info.frames,
            )
            video.write_lossless(output, stego, fps)

    def extract(
        self,
        container,
        *,
        num_video: int = 1,
        device: str = "auto",
        weights_path=None,
        progress=None,
        **_,
    ) -> Secret | list[Secret]:
        """Извлекает секрет. При num_video > 1 возвращает список из num_video секретов
        (ролики — mp4 для просмотра, изображения — PNG), по одному на каждый спрятанный."""
        from stego.engines.lfvsn.device import resolve_device

        dev = resolve_device(device)  # проверит torch/устройство до тяжёлого импорта runner
        from stego.engines.lfvsn import runner

        image_index = video.stego_stream_index(container, "lfvsn-image")
        info = video.probe(container, video_index=image_index)
        fps = Fraction(info.fps).limit_denominator(1_000_000)
        with (
            closing(video.iter_frames(container, video_index=image_index)) as stego,
            tempfile.TemporaryDirectory(prefix="lfvsn_") as tmp,
        ):
            frames = runner.iter_reveal(
                stego,
                num_video=num_video,
                device=dev,
                weights_path=weights_path,
                progress=progress,
                total=info.frames,
            )
            if image_index:
                from PIL import Image

                with closing(frames) as images:
                    frame = next(images)
                recovered = frame if num_video > 1 else [frame]
                secrets = []
                for i, img in enumerate(recovered):
                    buffer = io.BytesIO()
                    Image.fromarray(img).save(buffer, format="PNG")
                    name = (
                        f"recovered_secret_{i + 1}.png"
                        if len(recovered) > 1
                        else "recovered_secret.png"
                    )
                    secrets.append(Secret(buffer.getvalue(), filename=name, media_type="image/png"))
                return secrets[0] if num_video == 1 else secrets
            if num_video > 1:
                # N роликов пишутся параллельно, по кадру из каждого выхода сети.
                paths = [Path(tmp) / f"recovered_secret_{i + 1}.mp4" for i in range(num_video)]
                writers = [video.FrameWriter(p, fps, lossless=False) for p in paths]
                try:
                    for group in frames:
                        for writer, img in zip(writers, group, strict=False):
                            writer.write(img)
                finally:
                    for writer in writers:
                        writer.close()
                return [
                    Secret(p.read_bytes(), filename=p.name, media_type="video/mp4") for p in paths
                ]
            out = Path(tmp) / "recovered_secret.mp4"
            video.write_viewable(out, frames, fps)
            data = out.read_bytes()
        return Secret(data, filename="recovered_secret.mp4", media_type="video/mp4")

    @staticmethod
    def _is_video(secret: Secret) -> bool:
        return (
            secret.media_type.startswith("video/")
            or Path(secret.filename).suffix.lower() in _VIDEO_SUFFIXES
        )

    @staticmethod
    def _iter_secret_frames(secret: Secret, size_wh):
        """Читает секрет по кадру; короткий ролик повторно открывается с диска, а не копируется."""
        from PIL import Image

        def resize(frame):
            if (frame.shape[1], frame.shape[0]) == size_wh:
                return frame
            return np.array(Image.fromarray(frame).resize(size_wh, Image.Resampling.BILINEAR))

        if LFVSNVideoEngine._is_video(secret):
            with tempfile.TemporaryDirectory(prefix="lfvsn_sec_") as tmp:
                path = Path(tmp) / (Path(secret.filename).name or "secret.mkv")
                path.write_bytes(secret.data)
                while True:
                    count = 0
                    with closing(video.iter_frames(path)) as frames:
                        for frame in frames:
                            yield resize(frame)
                            count += 1
                    if not count:
                        raise ContainerError("в секретном видео нет кадров")
        else:
            try:
                with Image.open(io.BytesIO(secret.data)) as image:
                    frame = resize(np.array(image.convert("RGB")))
            except Exception as e:
                raise ContainerError(
                    "LF-VSN прячет видео или изображение; секрет не читается"
                ) from e
            while True:
                yield frame
