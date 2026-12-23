"""One command for the studio, image generation and mesh generation."""

import argparse
import sys
from pathlib import Path

USAGE = """usage: palette {setup,web,image,mesh,asset,tool} ...

  setup   download the engine and quantized models, then prepare textures
  web     open the studio: create or import images, star them, build 3D assets
  image   generate or edit reference images (setup, fetch, probe, run, edit, ...)
  mesh    build octrees and meshes from images (setup, run, paint, lod, demo, ...)
  asset   improve a finished asset from scripts (find, open, sculpt, publish, texture, animate, ...)
  tool    run a bundled tool that refines or animates assets (sculta, bonedry)

Add --help after a command for its options."""


def web_parser():
    p = argparse.ArgumentParser(prog="palette web", description="Open the local studio on 127.0.0.1.")
    p.add_argument("--private", action="store_true", help="require a per-session browser link")
    p.add_argument("--port", type=int, default=7860, help="local port (default 7860)")
    p.add_argument("--inputs", type=Path, default=Path("inputs"), help="folder of imported images")
    p.add_argument("--approved", type=Path, default=Path("approved"), help="approved images of an earlier version, starred once at the first start")
    p.add_argument("--output", type=Path, default=Path("output"), help="image generation and history folder")
    p.add_argument("--assets", type=Path, default=Path("assets"), help="folder of finished 3D assets")
    p.add_argument("--no-open", action="store_true", help="print the URL without opening a browser")
    p.add_argument("--sd-cli", help="path to sd-cli (also PALETTE_SD_CLI)")
    p.add_argument("--weights", type=Path, default=Path("weights"), help="image model root")
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv else "--help"
    if command in ("-h", "--help"):
        print(USAGE)
        return 0
    if command == "setup":
        from .setup import main as run

        return run(argv)
    if command in ("image", "web"):
        from .setup import select_engine

        select_engine()
    if command == "image":
        from .images.cli import main as run

        return run(argv)
    if command == "mesh":
        from .mesh.cli import entrypoint as run

        return run(argv)
    if command == "asset":
        from .refine import main as run

        return run(argv)
    if command == "tool":
        from .tools import main as run

        return run(argv)
    if command == "web":
        from .studio.web import serve

        args = vars(web_parser().parse_args(argv))
        try:
            serve(**args)
        except (OSError, ValueError) as exc:
            print(f"palette: {exc}", file=sys.stderr)
            return 1
        return 0
    print(f"palette: unknown command {command!r}\n\n{USAGE}", file=sys.stderr)
    return 2


def entrypoint():
    raise SystemExit(main())
