"""Build the Rust programs that sculpt and animate finished assets.

The voxel tools are our own, in `native/`. The others are compiled from a pinned commit into
.vendor/bin with their own lockfile. Their sources stay next to them, because they hold the
documentation of that exact version.
"""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .mesh.models import VENDOR, checkout

# name: (repository, commit, cargo package)
TOOLS = {
    "bonedry": (
        "https://github.com/wrong-nebula/bonedry.git",
        "d9e347466d24891163e0ead9c23fe6a5d262b4a3",
        "bonedry-cli",
    ),
}


def binary(name):
    return VENDOR / "bin" / name


def source(name):
    return VENDOR / f"{name}-{TOOLS[name][1][:10]}"


def ready(name):
    """A binary of an older pinned commit counts as missing."""
    stamp = binary(name).with_suffix(".commit")
    return binary(name).is_file() and stamp.is_file() and stamp.read_text().strip() == TOOLS[name][1]


def build(name):
    if ready(name):
        print(f"  Keeping {binary(name)}")
        return
    url, commit, package = TOOLS[name]
    if not source(name).is_dir():
        VENDOR.mkdir(parents=True, exist_ok=True)
        checkout(source(name), url, commit)
    print(f"  Compiling {name}", flush=True)
    folder = binary(name).parent
    folder.mkdir(parents=True, exist_ok=True)
    # Build files take several hundred MB, so they are not kept.
    with tempfile.TemporaryDirectory(dir=VENDOR, prefix=".cargo-") as target:
        subprocess.run(
            ["cargo", "build", "--quiet", "--release", "--locked", "--package", package],
            cwd=source(name),
            env=os.environ | {"CARGO_TARGET_DIR": target},
            check=True,
        )
        staged = Path(target) / f"{name}.new"
        shutil.copy2(Path(target) / "release" / name, staged)
        staged.replace(binary(name))
    subprocess.run([binary(name), "--version"], check=True, stdout=subprocess.DEVNULL)
    binary(name).with_suffix(".commit").write_text(commit + "\n")
    print(f"  Installed {binary(name)}")


NATIVE = Path(__file__).resolve().parent.parent / "native"
MODULE = Path(__file__).resolve().parent / "mesh" / "_native.abi3.so"


def _native_version():
    """The voxel tools are out of date when any of their sources changed."""
    files = [NATIVE / "Cargo.toml", NATIVE / "Cargo.lock", *sorted((NATIVE / "src").glob("*.rs"))]
    return hashlib.sha256(b"".join(file.name.encode() + file.read_bytes() for file in files)).hexdigest()


def native_ready():
    stamp = MODULE.with_suffix(".version")
    if not (NATIVE / "Cargo.toml").is_file():
        return MODULE.is_file()
    return MODULE.is_file() and stamp.is_file() and stamp.read_text().strip() == _native_version()


def build_native():
    if native_ready():
        print("  Keeping the voxel tools")
        return
    print("  Compiling the voxel tools", flush=True)
    VENDOR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=VENDOR, prefix=".cargo-") as target:
        subprocess.run(
            ["cargo", "build", "--quiet", "--release", "--locked"],
            cwd=NATIVE,
            env=os.environ | {"CARGO_TARGET_DIR": target, "PYO3_PYTHON": sys.executable},
            check=True,
        )
        # A running program keeps the old file.
        staged = MODULE.with_suffix(".new")
        shutil.copy2(Path(target) / "release" / "lib_native.so", staged)
        staged.replace(MODULE)
    MODULE.with_suffix(".version").write_text(_native_version() + "\n")
    print(f"  Installed {MODULE}")


def main(argv):
    """Run a tool with the given arguments, e.g. `palette tool bonedry spec`."""
    if not argv or argv[0] not in TOOLS:
        print(f"usage: palette tool {{{','.join(TOOLS)}}} ...", file=sys.stderr)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    name, *rest = argv
    if not ready(name):
        print(f"palette: {name} is not built. Run ./install.sh", file=sys.stderr)
        return 1
    return subprocess.run([binary(name), *rest]).returncode
