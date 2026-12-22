"""Isolate the subject of opaque images. The shape model builds walls from a visible background."""

from pathlib import Path
import hashlib
import os
import sys
import tempfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from .files import IMAGES, inputs
from .metrics import measure
from .models import digest

URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
SHA256 = "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"
VERSION = "isnet-1"


def weights():
    path = Path.home() / ".cache" / "maquette" / "isnet-general-use.onnx"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the background removal model (179 MB)", flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            checksum = hashlib.sha256()
            with urllib.request.urlopen(URL, timeout=60) as source:
                while chunk := source.read(2**20):
                    checksum.update(chunk)
                    tmp.write(chunk)
            tmp.close()
            if checksum.hexdigest() != SHA256:
                raise RuntimeError("The background removal model failed its SHA-256 check. Try again.")
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return path


def is_cut_out(rgba):
    """Trust an existing alpha channel once it hides a visible part of the picture."""
    return (np.asarray(rgba.getchannel("A")) < 128).mean() > 0.01


def load_matte():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    session = onnxruntime.InferenceSession(str(weights()), options, providers=["CPUExecutionProvider"])

    def matte(rgb):
        small = np.asarray(rgb.resize((1024, 1024), Image.Resampling.LANCZOS), np.float32)
        x = (small / max(float(small.max()), 1e-6) - 0.5).transpose(2, 0, 1)[None]
        y = session.run(None, {session.get_inputs()[0].name: x})[0][0, 0]
        low, high = float(y.min()), float(y.max())
        if high - low < 1e-6:
            raise ValueError("No subject found. Use an image with a transparent background.")
        mask = Image.fromarray(np.rint((y - low) / (high - low) * 255).astype(np.uint8))
        return mask.resize(rgb.size, Image.Resampling.LANCZOS)

    return matte


def _current(path, key):
    try:
        with Image.open(path, formats=["PNG"]) as image:
            return image.text.get("maquette") == key
    except OSError:
        return False


def cut_out(args, folder):
    """Write one RGBA PNG per input. Bad images are left out, so the rest of the batch continues."""
    matte = None
    folder.mkdir(parents=True, exist_ok=True)
    for src in inputs(args.inputs, IMAGES):
        dest = folder / (src.stem + ".png")
        try:
            key = f"{VERSION}:{digest(src)}"
            with measure(args, "cutout", gpu=False, item=src) as row:
                if _current(dest, key):
                    row["status"] = "cached"
                    continue
                dest.unlink(missing_ok=True)
                with Image.open(src) as image:
                    rgba = ImageOps.exif_transpose(image).convert("RGBA")
                if is_cut_out(rgba):
                    row["status"] = "transparent"
                else:
                    matte = matte or load_matte()
                    rgba.putalpha(matte(rgba.convert("RGB")))
                    if not is_cut_out(rgba) or not rgba.getchannel("A").point(lambda a: a > 127).getbbox():
                        raise ValueError("Could not separate the subject from its background.")
                info = PngInfo()
                info.add_text("maquette", key)
                work = dest.with_suffix(".tmp")
                rgba.save(work, format="PNG", pnginfo=info)
                work.replace(dest)
        except Exception as exc:
            print(f"{src}: {exc}", file=sys.stderr)
