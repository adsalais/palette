"""Download and prepare everything the studio needs. Safe to run again: finished steps are skipped."""

import argparse
from ctypes.util import find_library
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ENGINE_TAG = "master-1281-b76a6c3"
ENGINE_URL = (
    f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{ENGINE_TAG}/"
    "sd-master-b76a6c3-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
)
ENGINE_SHA256 = "edf7117ad9f54f17289cb0a7319b95396e30a7f3fa043a38f9c9baff5a55f476"
# Approximate download sizes in decimal GB.
SHAPE_GB, PAINT_GB = 4.9, 13.4
ROOT = Path(__file__).resolve().parents[1]


def engine(folder):
    """Unpack the pinned Vulkan build. It needs a driver but no CUDA toolkit or compiler."""
    binary = folder / "sd-cli"
    if binary.is_file():
        print(f"  Keeping {binary}")
        return
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The bundled engine is for Linux x86-64. Build one with: palette image setup")
    if folder.exists():
        raise RuntimeError(f"{folder} exists without sd-cli. Move it aside and run this again.")
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".sd-") as tmp:
        archive, unpacked = Path(tmp) / "sd.zip", Path(tmp) / "sd"
        print(f"  Downloading {ENGINE_URL.rsplit('/', 1)[1]} (49 MB)", flush=True)
        with urllib.request.urlopen(ENGINE_URL, timeout=60) as source, archive.open("wb") as target:
            shutil.copyfileobj(source, target)
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != ENGINE_SHA256:
                raise RuntimeError("The engine archive failed its SHA-256 check. Try again.")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(unpacked)
            for entry in bundle.infolist():
                # zipfile drops permissions. sd-cli must stay executable.
                if not entry.is_dir() and (mode := entry.external_attr >> 16 & 0o777):
                    (unpacked / entry.filename).chmod(mode)
        unpacked.replace(folder)
    print(f"  Installed {binary}")


def image_weights(model, folder):
    from .images.models import MODELS

    for file in MODELS[model].files:
        if file.present(folder):
            print(f"  Keeping {folder / file.filename}")
        else:
            print(f"  Downloading {file.filename} ({file.gb:g} GB)", flush=True)
            file.fetch(folder)


def shape_weights(model, quant):
    """Fetch official weights, then pack the denoiser once. The packed copy is reused by every run."""
    from .mesh.models import pack, setup

    setup(["Hunyuan3D-2.1" if model == "2.1" else "Hunyuan3D-2"])
    pack(model, quant, Path.home() / ".cache" / "hy3d")


def background_weights():
    from .mesh.cutout import weights

    print(f"  {weights()}")


def texture_weights():
    from .mesh.models import setup
    from .mesh.paint import paint_weights

    setup(["Hunyuan3D-2"])
    print(f"  {paint_weights()}")


def rasterizer_loads():
    """Import it in a fresh process: a module built for another PyTorch exists but does not load."""
    test = [sys.executable, "-c", "import torch, custom_rasterizer_kernel"]
    return subprocess.run(test, capture_output=True).returncode == 0


def rasterizer():
    from .mesh.models import setup

    if rasterizer_loads():
        print("  Already built")
        return
    setup(["Hunyuan3D-2"])  # Every shape model uses the rasterizer of 2.0.
    print("  Compiling, about a minute", flush=True)
    subprocess.run([ROOT / "scripts" / "build-rasterizer.sh"], check=True)
    if not rasterizer_loads():
        raise RuntimeError("The rasterizer was built but does not load. Check the messages above.")


def refine_tools():
    from .tools import TOOLS, build, build_native

    build_native()
    for name in TOOLS:
        build(name)


def refine_tools_ready():
    from .tools import TOOLS, native_ready, ready

    return native_ready() and all(map(ready, TOOLS))


def missing_tools(texture, refine):
    """Look before downloading gigabytes. Returns one line per problem."""
    problems = []
    if not shutil.which("nvidia-smi"):
        problems.append("nvidia-smi is missing. Install the NVIDIA driver.")
    if not find_library("vulkan"):
        problems.append("The Vulkan loader is missing. On Ubuntu: sudo apt install libvulkan1")
    if texture and not rasterizer_loads():
        if not shutil.which("nvcc") or not any(map(shutil.which, ("g++-13", "g++-12", "g++-11", "g++"))):
            problems.append(
                "Textures need nvcc and a C++ compiler. On Ubuntu: "
                "sudo apt install nvidia-cuda-toolkit g++-13 (g++-12 if nvcc is older than 12.4). Or skip them with --no-texture."
            )
    if refine and not refine_tools_ready() and not shutil.which("cargo"):
        problems.append(
            "Sculpting and animating assets needs Rust 1.85 or later. "
            "Install it from https://rustup.rs or skip it with --no-refine."
        )
    return problems


def check_gpu(folder):
    from .images.backend import installed_devices

    names = [name for _, name in installed_devices(folder / "sd-cli")]
    if not any("nvidia" in name.lower() for name in names):
        raise RuntimeError(f"The image engine sees no NVIDIA GPU (found: {', '.join(names) or 'none'}).")
    print(f"  {next(name for name in names if 'nvidia' in name.lower())}")


def isolated(target, *params):
    """Weight preparation needs several GB of RAM. Return it before the next step."""
    from .mesh.pipeline import isolated as run

    run(target, *params)


def main(argv=None):
    p = argparse.ArgumentParser(prog="palette setup", description=__doc__)
    p.add_argument("--image-model", choices=["klein-q4", "klein-q5"], default="klein-q4")
    p.add_argument("--shape-model", choices=["2.0", "2.1", "mini"], default="2.0")
    p.add_argument("--quant", choices=["fp4", "fp8"], default="fp4", help="packed shape model precision")
    p.add_argument("--no-texture", action="store_true", help=f"skip texturing (saves about {PAINT_GB:g} GB)")
    p.add_argument("--no-refine", action="store_true", help="skip the tools that sculpt and animate assets")
    p.add_argument("--dry-run", action="store_true", help="list the steps without downloading")
    args = p.parse_args(argv)
    shape = "Hunyuan3D " + args.shape_model + ("" if args.shape_model == "mini" else " " + args.quant.upper())
    # Local builds come first, so a compiler problem shows up before the large downloads.
    steps = [] if args.no_texture else [("Texture rasterizer, compiled here", rasterizer)]
    if not args.no_refine:
        steps.append(("Voxel tools and BoneDry, compiled here", refine_tools))
    steps += [
        ("Image engine, stable-diffusion.cpp Vulkan", engine, Path("sd").resolve()),
        ("GPU check", check_gpu, Path("sd").resolve()),
        ("Image model " + args.image_model, image_weights, args.image_model, Path("weights").resolve()),
        ("Background removal model", background_weights),
        (f"Shape model, {shape}", isolated, shape_weights, args.shape_model, args.quant),
    ]
    if not args.no_texture:
        steps.append(("Texture models", isolated, texture_weights))
    if problems := missing_tools(not args.no_texture, not args.no_refine):
        print("Missing:\n  " + "\n  ".join(problems), file=sys.stderr)
        if not args.dry_run:
            return 1
    failed = []
    for number, (title, action, *params) in enumerate(steps, 1):
        print(f"[{number}/{len(steps)}] {title}", flush=True)
        if args.dry_run:
            continue
        try:
            action(*params)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"  Failed: {exc}", file=sys.stderr)
            failed.append(title)
    if failed:
        print(f"\nIncomplete: {', '.join(failed)}. Fix the messages above and run this again.", file=sys.stderr)
        return 1
    if not args.dry_run:
        print("\nReady. Start the studio with ./palette.sh")
    return 0


def select_engine():
    """Use the installed engine on the NVIDIA GPU unless the environment already chooses."""
    from .images.backend import BUILD_ROOT, installed_devices

    binary = Path("sd/sd-cli").resolve()
    if os.getenv("PALETTE_SD_CLI") or (BUILD_ROOT / "build/bin/sd-cli").is_file() or not binary.is_file():
        return
    os.environ["PALETTE_SD_CLI"] = str(binary)
    if os.getenv("PALETTE_DEVICE") or os.getenv("GGML_VK_VISIBLE_DEVICES"):
        os.environ.setdefault("PALETTE_DEVICE", "vulkan0")
        return
    found = installed_devices(binary)
    index = next((i for i, name in found if "nvidia" in name.lower()), found[0][0] if found else None)
    if index is not None:
        # Hide other GPUs, so an integrated one is never picked by automatic placement.
        os.environ["GGML_VK_VISIBLE_DEVICES"] = index
        os.environ["PALETTE_DEVICE"] = "vulkan0"
