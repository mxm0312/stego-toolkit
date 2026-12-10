import io
import time
import zipfile
from pathlib import Path

from stego.core import registry
from stego.core.engine import StegoEngine
from stego.core.types import CapacityInfo, ExtractResult, PackResult, Secret

_NEURAL_ENGINES = {"lfvsn", "steganogan"}


def _secrets_zip(secrets: list[Secret]) -> Secret:
    """Собирает несколько восстановленных секретов в один zip-архив."""
    buffer = io.BytesIO()
    seen: set[str] = set()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in secrets:
            name = item.filename or f"secret_{len(seen) + 1}.bin"
            stem, suffix = Path(name).stem, Path(name).suffix
            i = 2
            while name in seen:  # уникальные имена внутри архива
                name = f"{stem}_{i}{suffix}"
                i += 1
            seen.add(name)
            zf.writestr(name, item.data)
    return Secret(buffer.getvalue(), filename="recovered_secrets.zip", media_type="application/zip")


class Steganographer:
    """Фасад: инициализируется движком (объектом или именем) и делегирует ему работу."""

    def __init__(self, engine: StegoEngine | str):
        self.engine = registry.get(engine) if isinstance(engine, str) else engine

    def capacity(self, container: str | Path, **params) -> CapacityInfo:
        return self.engine.capacity(container, **params)

    def pack(
        self,
        container: str | Path,
        secret: Secret | str | bytes | Path | list,
        output: str | Path,
        **params,
    ) -> PackResult:
        if isinstance(secret, (list, tuple)):
            secrets = [Secret.coerce(s) for s in secret]
        else:
            secrets = Secret.coerce(secret)
        container_path = Path(container)
        output_path = Path(output)

        container_size = container_path.stat().st_size

        cap_params = {k: v for k, v in params.items() if k != "progress"}
        try:
            cap = self.engine.capacity(container_path, **cap_params)
            capacity_bytes = cap.usable_bytes
            width = cap.details.get("width", 0)
            height = cap.details.get("height", 0)
            frames = cap.details.get("frames", 1)
        except Exception:
            capacity_bytes = width = height = frames = 0

        device = self._detect_device(params)

        t0 = time.perf_counter()
        self.engine.pack(container_path, secrets, output_path, **params)
        elapsed = time.perf_counter() - t0

        total_size = sum(s.size for s in secrets) if isinstance(secrets, list) else secrets.size

        return PackResult(
            elapsed_s=elapsed,
            secret_bytes=total_size,
            stego_size_bytes=output_path.stat().st_size,
            container_size_bytes=container_size,
            capacity_bytes=capacity_bytes,
            width=width,
            height=height,
            frames=frames,
            device=device,
        )

    def extract(
        self,
        container: str | Path,
        output_dir: str | Path | None = None,
        **params,
    ) -> ExtractResult:
        container_path = Path(container)
        stego_size = container_path.stat().st_size
        device = self._detect_device(params)

        t0 = time.perf_counter()
        recovered = self.engine.extract(container_path, **params)
        elapsed = time.perf_counter() - t0

        if isinstance(recovered, list):
            secret = _secrets_zip(recovered)
            secrets = recovered
        else:
            secret, secrets = recovered, []

        if output_dir is not None:
            secret.save(output_dir)
            for item in secrets:  # рядом с zip — и каждый файл по отдельности
                item.save(output_dir)

        return ExtractResult(
            secret=secret,
            elapsed_s=elapsed,
            stego_size_bytes=stego_size,
            device=device,
            secrets=secrets,
        )

    def _detect_device(self, params: dict) -> str | None:
        if self.engine.name not in _NEURAL_ENGINES:
            return None
        device_param = params.get("device", "auto")
        try:
            import torch

            if device_param in (None, "auto"):
                return "cuda" if torch.cuda.is_available() else "cpu"
            if device_param in ("cpu", "cuda"):
                return device_param
        except ImportError:
            pass
        return "cpu"

    def __repr__(self) -> str:
        return f"Steganographer(engine={self.engine.name!r})"
