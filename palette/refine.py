"""Commands for improving a finished asset from scripts: sculpt it in voxels, then animate it."""

import argparse
import json
import re
import runpy
import secrets
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ASSETS, WORK = Path("assets"), Path("refine")
# What an asset keeps so that a later session can go on from it.
WORK_FILES = "voxels.py", "rig.py", "origin.svo.npz"
VOXEL, GAME, MOVING = "-voxel", "-game", "-animated"
LEVELS = 7  # the game model and lighter ones for farther away
TEMPLATE = '''"""{name} sculpted in voxels.

It always starts from the generated octree, so this file is the whole recipe.
"""

from palette.mesh.shapes import ball, block, braid, chain, disc, join, ring, tube


def sculpt(v):
    # v is a palette.mesh.voxels.Voxels. Change this file and run `palette asset sculpt` again.
    pass
'''
RIG_TEMPLATE = '''"""Skeleton and clips for {name}."""


def rig(r):
    # r is a palette.mesh.animate.Rig. Read the places of the joints off the rulers of
    # `palette asset show`. Limbs are those at +X, the other side is mirrored.
    r.biped(
        hips=(0, -0.05), spine=(0, 0.12), chest=(0, 0.3), neck=(0, 0.55), top=(0, 0.95),
        shoulder=(0.2, 0.48), elbow=(0.47, 0.48), wrist=(0.75, 0.48), hand=(0.92, 0.48),
        hip=(0.12, -0.1), knee=(0.13, -0.5), ankle=(0.13, -0.88), toe=(0.15, -0.95, 0.15),
    )
    r.arms(down=65, bend=15)
    r.clip("idle", "idle_breathe(amp=1.0)", duration=3)
    r.clip("walk", "walk_cycle(speed=0.8, stride=0.6)")
'''


def _assets():
    from .studio.batches import Batches

    return Batches(ASSETS.resolve())


def _original(name):
    for suffix in (MOVING, GAME, *(f"-lod{k}" for k in range(1, LEVELS)), VOXEL, "-refined"):  # the last is an old one
        name = name.removesuffix(suffix)
    return name


def _workspace(name):
    folder = WORK / _original(name)
    if not (folder / "origin.svo.npz").is_file():
        raise ValueError(f"{name} is not open. Run: palette asset open {name}")
    return folder


def find(args):
    words = [word.lower() for word in args.words if word.lower() not in ("the", "a", "my")]
    assets = _assets().list()
    text = [" ".join([a["id"], *a["tags"]]).lower() for a in assets]
    chosen = [a for a, t in zip(assets, text) if all(word in t for word in words)]
    if not chosen:
        print("No name or tag matches. All assets, with previews to look at:")
        chosen = assets
    for a in chosen:
        folder = ASSETS / a["id"]
        shape = "shape" if a["octree"] or (folder / "work/origin.svo.npz").is_file() else "NO SHAPE FILE"
        print(f"{a['id']}  [{', '.join(a['tags'])}]  {shape}  {folder / a['preview']['path'] if a['preview'] else ''}")


def open_asset(args):
    asset = _assets().describe(args.name)
    source = ASSETS / args.name
    folder = WORK / _original(args.name)
    earlier = source / "work"
    octree = earlier / "origin.svo.npz"
    if not octree.is_file():
        if not asset["octree"]:
            raise ValueError(f"{args.name} has no shape file (.svo.npz), so it cannot be reshaped")
        octree = source / asset["octree"]["path"]
    if not asset["image"]:
        raise ValueError(f"{args.name} has no source image")
    script = folder / "voxels.py"
    if script.is_file() and not args.fresh:
        print(f"Keeping the edits in {script}. Use --fresh to start over.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if script.is_file():
            script.replace(folder / f"voxels-{datetime.now():%Y%m%d-%H%M%S}.py")
        if (earlier / "voxels.py").is_file() and not args.fresh:
            for file in WORK_FILES:
                if (earlier / file).is_file():
                    shutil.copyfile(earlier / file, folder / file)
        else:
            script.write_text(TEMPLATE.format(name=args.name), encoding="utf-8")
    shutil.copyfile(octree, folder / "origin.svo.npz")
    shutil.copyfile(source / asset["image"]["path"], folder / "source.png")
    for file in ("start.vox", "paint.npz"):
        (folder / file).unlink(missing_ok=True)
    (folder / "asset.json").write_text(json.dumps({"name": args.name}), encoding="utf-8")
    sculpt(argparse.Namespace(name=args.name))
    show(argparse.Namespace(name=args.name, view=[], base=False, clay=False, size=700, columns=3))
    print(f"Workspace: {folder}")


def _start(folder):
    """The voxels before any edit, and the colors they start with. Both are kept for the next run."""
    from .mesh.bake import generated_paint, picture_paint
    from .mesh.surface import Surface
    from .mesh.voxels import Voxels, from_octree

    cache = folder / "start.vox"
    if cache.is_file():
        v = Voxels.load(cache)
    else:
        v = from_octree(Surface.load(folder / "origin.svo.npz"))
        v.save(cache)
    # Earlier results of this workspace must not become the paint.
    original = ASSETS / _original(_origin(folder))
    glb = _assets().describe(original.name)["textured"] if original.is_dir() else None
    if glb:
        return v, generated_paint(original / glb["path"], v, folder / "paint.npz")
    return v, picture_paint(folder / "source.png", v)


def _sculpture(folder):
    """The result of the last `sculpt`."""
    from .mesh.voxels import Voxels

    if not (folder / "sculpture.vox").is_file():
        raise ValueError(f"Nothing sculpted yet. Run: palette asset sculpt {folder.name}")
    v = Voxels.load(folder / "sculpture.vox")
    v.dress(_start(folder)[1])
    return v


def sculpt(args):
    import time

    folder, start = _workspace(args.name), time.monotonic()
    script = folder / "voxels.py"
    if not script.is_file():
        script.write_text(TEMPLATE.format(name=args.name), encoding="utf-8")
    v, paint = _start(folder)
    v.dress(paint, fresh=True)
    runpy.run_path(str(script))["sculpt"](v)
    v.prune()
    v.join()
    v.save(folder / "sculpture.vox")
    levels = v.levels()
    print(f"{sum(levels):,} bricks, per level {levels}, {v.memory() / 2**20:.0f} MB, {time.monotonic() - start:.0f} s")


def parse_view(text):
    """A name from VIEWS or YAW,PITCH,X,Y,Z,SPAN."""
    from .mesh.views import VIEWS

    if text in VIEWS:
        return VIEWS[text]
    values = [float(v) for v in text.split(",")]
    if len(values) != 6 or values[5] <= 0:
        raise ValueError(f"View {text!r} is not one of {', '.join(VIEWS)} or YAW,PITCH,X,Y,Z,SPAN")
    return values[0], values[1], tuple(values[2:5]), values[5]


def show(args):
    """Draw the voxels themselves. This needs no mesh and no texture."""
    from PIL import Image

    from .mesh.views import sheet

    folder = _workspace(args.name)
    if args.base:
        v, paint = _start(folder)
        v.dress(paint, fresh=True)
    else:
        v = _sculpture(folder)
    pictures = [v.picture(parse_view(view), args.size, args.clay) for view in args.view or ("front", "left", "back")]
    if not args.view:
        with Image.open(folder / "source.png") as image:
            image = image.convert("RGBA")
            canvas = Image.new("RGBA", image.size, "white")
            canvas.alpha_composite(image)
            canvas.thumbnail((args.size, args.size))
            pictures.insert(0, canvas.convert("RGB"))
    out = folder / ("base.png" if args.base else "shape.png")
    sheet(pictures, min(args.columns, len(pictures)), out)
    print(f"Wrote {out}")


def publish(args):
    from .mesh.bake import design

    folder = _workspace(args.name)
    v, out = _sculpture(folder), folder / "design.glb"
    print(f"{design(v, out):,} triangles")
    v.picture((20, 5, (0, 0, 0), 2.1), 512).save(folder / "design.png")
    if not args.draft:
        _add_to_library(folder, _origin(folder), out, VOXEL, folder / "design.png")


def bake(args):
    from .mesh.bake import bake as build

    folder = _workspace(args.name)
    models = [(folder / "game.glb", GAME), *((folder / f"lod{k}.glb", f"-lod{k}") for k in range(1, args.levels))]
    done = build(_sculpture(folder), [path for path, _ in models], args.max_faces, args.size)
    for k, (count, error, size) in enumerate(done):
        print(f"{models[k][0].name}: {count:,} triangles, textures of {size}, error {error:.4f}", flush=True)
    if not args.draft:
        for path, suffix in models:
            _add_to_library(folder, _origin(folder), path, suffix)


def _origin(folder):
    return json.loads((folder / "asset.json").read_text(encoding="utf-8"))["name"]


def animate(args):
    import numpy as np
    from PIL import Image

    from .mesh.animate import Rig, posed
    from .mesh.animate import animate as build
    from .mesh.glb import Glb
    from .mesh.views import read_colors, shade, sheet
    from .tools import ready

    folder = _workspace(args.name)
    if not ready("bonedry"):
        raise ValueError("BoneDry is not built. Run ./install.sh")
    script = folder / "rig.py"
    if not script.is_file():
        script.write_text(RIG_TEMPLATE.format(name=args.name), encoding="utf-8")
        print(f"Wrote an example to {script}. Set its joints, then run this again.")
        return
    model = folder / "game.glb"
    if not model.is_file():
        raise ValueError(f"There is no game model to animate yet. Run: palette asset bake {args.name} --draft")
    print(f"Animating {model}")
    glb = Glb.read(model)
    at = glb.doc["meshes"][0]["primitives"][0]["attributes"]
    points = glb.array(at["POSITION"])
    r = Rig(points, glb.array(at["NORMAL"]), read_colors(model, points))
    runpy.run_path(str(script))["rig"](r)
    out = folder / "animated.glb"
    build(r, model, out, folder)
    # The bones on the resting model, to check where the joints are.
    faces = glb.array(glb.doc["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3)
    pictures = [shade(points, faces, parse_view(v), 900) for v in ("front", "left")]
    draw_bones(pictures[0], r.bones, lambda p: (p[0], p[1]))
    draw_bones(pictures[1], r.bones, lambda p: (-p[2], p[1]))
    sheet(pictures, 2, folder / "rig.png")
    print(f"Wrote {folder / 'rig.png'}")
    moving = Glb.read(out)
    for clip in r.clips:
        low = [posed(moving, clip["name"], t)[:, 1].min() for t in np.linspace(0, 1, 9)]
        print(f"{clip['name']}: lowest point between {min(low):.3f} and {max(low):.3f}, 0 is the ground")
    if not args.draft:
        with Image.open(folder / "source.png") as image:
            image.verify()
        _add_to_library(folder, _origin(folder), out, MOVING)


def draw_bones(picture, bones, flat, span=2.1):
    from PIL import ImageDraw

    size, draw = picture.width, ImageDraw.Draw(picture)
    for _, head, tail, _ in bones.values():
        a, b = ((size / 2 + x * size / span, size / 2 - y * size / span) for x, y in (flat(head), flat(tail)))
        draw.line((*a, *b), fill="cyan", width=3)
        draw.ellipse((a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5), fill="red")


def frames(args):
    import numpy as np

    from .mesh.albedo import read_paint
    from .mesh.animate import posed
    from .mesh.glb import Glb
    from .mesh.preview import bilinear
    from .mesh.views import shade, sheet

    folder = _workspace(args.name)
    path = folder / "animated.glb"
    if not path.is_file():
        raise ValueError(f"Nothing animated yet. Run: palette asset animate {args.name}")
    glb = Glb.read(path)
    primitive = glb.doc["meshes"][0]["primitives"][0]
    _, uv, pixels = read_paint(path)
    # Join the copies along texture seams, for smooth shading.
    _, first, same = np.unique(
        glb.array(primitive["attributes"]["POSITION"]), axis=0, return_index=True, return_inverse=True
    )
    faces = same.ravel()[glb.array(primitive["indices"]).reshape(-1, 3)]
    view = parse_view(args.view) if args.view else (30, 0, (0, 1, 0), 2.3)

    def colors(f, w):
        return bilinear(pixels, np.einsum("ij,ijk->ik", w, uv[f]))

    pictures = [
        shade(posed(glb, args.clip, t)[first], faces, view, args.size, colors) for t in np.linspace(0, 1, args.count)
    ]
    out = folder / f"frames-{args.clip}.png"
    sheet(pictures, args.columns, out)
    print(f"Wrote {out}")


def _add_to_library(folder, origin, glb, suffix, preview=None):
    from .images.images import read_record, save_record
    from .mesh.models import digest
    from .mesh.preview import render_textured
    from .studio.batches import filenames

    options = read_record(ASSETS / origin / "asset.json")["options"]
    root, name = ASSETS.resolve(), _original(origin) + suffix
    names, staged = filenames(name), root / ".work" / f"{name}-{secrets.token_hex(3)}"
    (staged / "work").mkdir(parents=True)
    shutil.copyfile(glb, staged / names["textured"])
    shutil.copyfile(folder / "source.png", staged / names["image"])
    if preview:
        shutil.copyfile(preview, staged / names["preview"])
    else:
        render_textured(staged / names["textured"], staged / names["preview"])
    for file in WORK_FILES:
        if (folder / file).is_file():
            shutil.copyfile(folder / file, staged / "work" / file)
    dest = root / name
    tags = read_record(dest / "asset.json").get("tags", []) if dest.is_dir() else [suffix[1:]]
    save_record(
        staged / "asset.json",
        {
            "version": 1,
            "created": datetime.now(timezone.utc).isoformat(),
            # Its own digest: rebuilding the picture must never replace edited work.
            "source": {"name": names["image"], "sha256": digest(staged / names["textured"])},
            "tags": tags,
            "options": options,
            "files": {kind: names[kind] for kind in ("textured", "image", "preview")},
        },
    )
    if dest.is_dir():
        aside = root / f".replaced-{name}-{secrets.token_hex(3)}"
        dest.replace(aside)
        print(f"The previous version is in {aside}")
    staged.replace(dest)
    print(f"Published {name}")


def main(argv):
    p = argparse.ArgumentParser(prog="palette asset", description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    q = actions.add_parser("find", help="list assets whose name or tags contain all the words")
    q.add_argument("words", nargs="*")
    q.set_defaults(run=find)
    q = actions.add_parser("open", help="prepare a workspace with the generated shape in voxels")
    q.add_argument("name")
    q.add_argument("--fresh", action="store_true", help="start over without the earlier edits")
    q.set_defaults(run=open_asset)
    q = actions.add_parser("sculpt", help="apply the workspace's voxels.py: shape, color and material")
    q.add_argument("name")
    q.set_defaults(run=sculpt)
    q = actions.add_parser("show", help="draw the voxels with coordinates on the borders")
    q.add_argument("name")
    q.add_argument("--view", action="append", default=[], help="front, back, left, right, top or YAW,PITCH,X,Y,Z,SPAN")
    q.add_argument("--base", action="store_true", help="show the shape before the edits")
    q.add_argument("--clay", action="store_true", help="leave out the colors")
    q.add_argument("--size", type=int, default=700)
    q.add_argument("--columns", type=int, default=3)
    q.set_defaults(run=show)
    q = actions.add_parser("publish", help=f"add the sculpture with all its triangles to the library as NAME{VOXEL}")
    q.add_argument("name")
    q.add_argument("--draft", action="store_true", help="only write design.glb in the workspace")
    q.set_defaults(run=publish)
    q = actions.add_parser("bake", help=f"add light models with textures as NAME{GAME} and -lod1 to -lod6")
    q.add_argument("name")
    q.add_argument("--max-faces", type=int, default=100_000)
    q.add_argument("--size", type=int, default=4096, choices=(1024, 2048, 4096, 8192), help="texture size")
    q.add_argument(
        "--levels", type=int, default=LEVELS, choices=range(1, LEVELS + 1),
        help="how many models, the later ones for farther away",
    )
    q.add_argument("--draft", action="store_true", help="only write game.glb and lod1.glb to lod6.glb in the workspace")
    q.set_defaults(run=bake)
    q = actions.add_parser("animate", help=f"apply rig.py to the baked model and add it as NAME{MOVING}")
    q.add_argument("name")
    q.add_argument("--draft", action="store_true", help="only write animated.glb in the workspace")
    q.set_defaults(run=animate)
    q = actions.add_parser("frames", help="draw frames of a clip of animated.glb")
    q.add_argument("name")
    q.add_argument("clip")
    q.add_argument("--view", help="as in show, but the ground is at y=0")
    q.add_argument("--count", type=int, default=8)
    q.add_argument("--size", type=int, default=450)
    q.add_argument("--columns", type=int, default=4)
    q.set_defaults(run=frames)
    # A view can start with a minus sign, which argparse would take for an option.
    argv = re.sub(r"--view\0(?=-)", "--view=", "\0".join(argv)).split("\0") if argv else argv
    args = p.parse_args(argv)
    try:
        args.run(args)
    except ModuleNotFoundError as exc:
        if not (exc.name or "").endswith("_native"):
            raise
        print("palette asset: The voxel tools are not built. Run ./install.sh", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"palette asset: {exc}", file=sys.stderr)
        return 1
    return 0
