"""Shared bounded image access, file identity, and no-clobber publication."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import threading

from PIL import Image, ImageOps

FORMATS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_BYTES = 48 * 1024**2
MAX_PIXELS = 32 * 1024**2
_decoders = threading.BoundedSemaphore(2)


def signature(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def file_for(path, expected=None):
    if path.resolve() != path.absolute():
        raise ValueError("Linked images are not supported.")
    with open(
        path, "rb", opener=lambda p, flags: os.open(p, flags | getattr(os, "O_NOFOLLOW", 0))
    ) as stream:
        st = os.fstat(stream.fileno())
        stamp = signature(st)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= MAX_BYTES:
            raise ValueError("Choose a nonempty image up to 48 MiB.")
        if expected and stamp != expected:
            raise ValueError("Image changed. Refresh and retry.")
        yield stream
        if signature(os.fstat(stream.fileno())) != stamp:
            raise ValueError("Image changed while reading. Refresh and retry.")


def digest(path, expected=None):
    with file_for(path, expected) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def opened(path, *, stamp=None, edge=None, decode=False, expected_hash=None):
    fmt = FORMATS.get(path.suffix.lower())
    if not fmt:
        raise ValueError("Choose a PNG, JPEG or WebP image.")
    with _decoders, file_for(path, stamp) as stream:
        if expected_hash:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError("The reference changed. Select it again.")
            stream.seek(0)
        try:
            image = Image.open(stream, formats=[fmt.split("/")[1].upper()])
        except (Image.DecompressionBombError, OSError, SyntaxError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid {fmt} image or mismatched extension.") from exc
        with image:
            if (
                image.width * image.height > MAX_PIXELS
                or max(image.size) > 16384
                or getattr(image, "is_animated", False)
            ):
                raise ValueError("Use a still image up to 32 megapixels and 16384 pixels per side.")
            if decode or edge:
                try:
                    if edge:
                        image.thumbnail((edge, edge), Image.Resampling.LANCZOS, reducing_gap=1.5)
                    ImageOps.exif_transpose(image, in_place=True)
                    image.load()
                except (
                    OSError,
                    ValueError,
                    SyntaxError,
                    OverflowError,
                    Image.DecompressionBombError,
                ) as exc:
                    raise ValueError("Image is corrupt or incomplete.") from exc
            yield image


@contextmanager
def staged(folder, suffix=".tmp"):
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".refgen-", suffix=suffix, delete=False) as file:
        path = Path(file.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def save_record(path, data):
    with staged(path.parent) as temp:
        temp.write_text(json.dumps(data, allow_nan=False, default=str, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)


def publish(png, stem, info=None):
    """Claim the PNG by hard link. The sidecar is the completion record."""
    with staged(png.parent) as record:
        if info is not None:
            record.write_text(
                json.dumps(info, default=str, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
        version = 0
        while True:
            version += 1
            dest = png.parent / (stem + ("" if version == 1 else f"-v{version}") + ".png")
            sidecar = dest.with_suffix(".json")
            if sidecar.exists() or sidecar.is_symlink():
                continue
            try:
                os.link(png, dest)
            except FileExistsError:
                continue
            if info is not None:
                try:
                    os.link(record, sidecar)
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
            return dest


def number(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


@lru_cache(maxsize=1024)
def _record(path, stamp):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=number, parse_constant=number)


def read_record(path):
    try:
        st = path.lstat()
        if stat.S_ISREG(st.st_mode) and st.st_size <= 256000:
            data = _record(path, signature(st))
            if isinstance(data, dict):
                return data.copy()
    except (OSError, ValueError, RecursionError):
        pass
    return {}
