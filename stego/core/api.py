"""Функциональный фасад — тонкие обёртки над Steganographer для быстрых вызовов."""

from pathlib import Path

from stego.core.steganographer import Steganographer
from stego.core.types import CapacityInfo, ExtractResult, PackResult, Secret

DEFAULT_ENGINE = "lsb"


def capacity(container: str | Path, method: str = DEFAULT_ENGINE, **params) -> CapacityInfo:
    return Steganographer(method).capacity(container, **params)


def pack(
    container: str | Path,
    secret: Secret | str | bytes | Path | list,
    output: str | Path,
    method: str = DEFAULT_ENGINE,
    **params,
) -> PackResult:
    """`secret` — один секрет (Secret/путь/bytes/текст) или список секретов
    (LF-VSN прячет несколько видео в один контейнер, num_video = число секретов)."""
    return Steganographer(method).pack(container, secret, output, **params)


def extract(
    container: str | Path,
    output_dir: str | Path | None = None,
    method: str = DEFAULT_ENGINE,
    **params,
) -> ExtractResult:
    """Извлекает секрет; если движок вернул несколько (LF-VSN, num_video>1), в результате
    `result.secret` — zip-архив со всеми файлами, а сами они — в `result.secrets`."""
    return Steganographer(method).extract(container, output_dir, **params)
