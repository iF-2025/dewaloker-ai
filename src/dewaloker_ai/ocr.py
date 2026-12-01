import io
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore

from PIL import Image, ImageOps, UnidentifiedImageError

OCR_SLOTS = BoundedSemaphore(1)
MAX_PIXELS = 20_000_000


class InvalidPoster(ValueError):
    pass


class OCRUnavailable(RuntimeError):
    pass


def read_poster(data: bytes) -> str:
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in {"JPEG", "PNG"}:
                raise InvalidPoster("Only JPG or PNG is supported.")
            if original.width * original.height > MAX_PIXELS:
                raise InvalidPoster("The poster resolution is too large.")
            if not OCR_SLOTS.acquire(blocking=False):
                raise OCRUnavailable("OCR is busy.")
            try:
                image = ImageOps.exif_transpose(original).convert("L")
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "poster.png"
                    image.save(path)
                    return recognize(path)
            finally:
                OCR_SLOTS.release()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise InvalidPoster("The poster cannot be decoded.") from error


def recognize(path: Path) -> str:
    command = os.environ.get("TESSERACT_CMD", "tesseract")
    language = os.environ.get("OCR_LANGUAGE", "ind+eng")
    for page_mode in ("6", "11"):
        try:
            result = subprocess.run(
                [command, str(path), "stdout", "-l", language, "--psm", page_mode],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=True,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
        except FileNotFoundError as error:
            raise OCRUnavailable("OCR is not installed.") from error
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            continue
        if text := result.stdout.strip():
            return text[:10_000]
    raise OCRUnavailable("No readable text was found.")
