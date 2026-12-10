import argparse
import sys

from stego import capacity, extract, pack
from stego.core.exceptions import ContainerError, StegoError


def _fmt_bytes(n: int) -> str:
    x = float(n)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if x < 1024 or unit == "ГБ":
            return f"{x:.0f} {unit}" if unit == "Б" else f"{x:.1f} {unit}"
        x /= 1024


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stego", description="Стеганография в видео и картинках")
    parser.add_argument("--method", default="lsb")
    parser.add_argument("--bits-per-channel", type=int, default=1, help="LSB: бит на канал 1..4")
    parser.add_argument(
        "--browser-mp4",
        action="store_true",
        help="LSB: браузерный MP4; секрет в отдельной дорожке ключевых кадров без потерь",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="нейросети (LF-VSN / SteganoGAN): устройство (auto — GPU при наличии, иначе CPU)",
    )
    parser.add_argument("--num-video", type=int, default=1, help="LF-VSN: число секретных роликов")
    parser.add_argument(
        "--architecture",
        choices=["dense", "basic", "residual"],
        default="dense",
        help="SteganoGAN: архитектура сети (веса {architecture}.steg)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capacity", help="показать ёмкость контейнера")
    c.add_argument("container")

    p = sub.add_parser("pack", help="упаковать секрет в видео")
    p.add_argument("container")
    p.add_argument(
        "secret",
        nargs="+",
        help="путь(я) к файлам-секретам; LF-VSN прячет несколько видео в один контейнер "
        "(num_video берётся из числа файлов либо из --num-video)",
    )
    p.add_argument("-o", "--output", required=True)

    e = sub.add_parser("extract", help="извлечь секрет из видео")
    e.add_argument("container")
    e.add_argument("-o", "--output-dir", required=True)

    args = parser.parse_args(argv)
    # каждый движок берёт из params свои параметры, лишнее игнорирует через **_
    params = {
        "bits_per_channel": args.bits_per_channel,
        "browser_mp4": args.browser_mp4,
        "device": args.device,
        "num_video": args.num_video,
        "architecture": args.architecture,
    }

    try:
        if args.cmd == "capacity":
            info = capacity(args.container, method=args.method, **params)
            if args.method == "lfvsn":
                print("LF-VSN работает с кадрами; ёмкость сжатого файла в байтах неприменима.")
            else:
                print(
                    f"Ёмкость: {_fmt_bytes(info.usable_bytes)} "
                    f"(сырьё {_fmt_bytes(info.total_bytes)}, заголовок {info.overhead_bytes} Б)"
                )
            print(f"Параметры: {info.details}")
        elif args.cmd == "pack":
            if len(args.secret) > 1 and args.method != "lfvsn":
                raise ContainerError(
                    f"метод '{args.method}' прячет один файл; несколько — только lfvsn"
                )
            secret = args.secret if len(args.secret) > 1 else args.secret[0]
            result = pack(args.container, secret, args.output, method=args.method, **params)
            print(f"Готово: {args.output}")
            fill = "" if args.method == "lfvsn" else f"· заполнено {result.packing_ratio:.1%} "
            print(
                f"  {_fmt_bytes(result.secret_bytes)} → {_fmt_bytes(result.stego_size_bytes)} "
                f"{fill}· {result.elapsed_s:.1f}с"
                + (f" · {result.device}" if result.device else "")
            )
        elif args.cmd == "extract":
            result = extract(args.container, args.output_dir, method=args.method, **params)
            secrets = result.secrets or [result.secret]
            dev = f" · {result.device}" if result.device else ""
            print(f"Извлечено файлов: {len(secrets)} · {result.elapsed_s:.1f}с{dev}")
            for s in secrets:
                print(f"  {s.filename} ({_fmt_bytes(s.size)})")
    except StegoError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
