"""Commands for improving a finished asset from scripts: its shape, its texture and its motion."""

import argparse
import gc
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
WORK_FILES = "sculpt.py", "texture.py", "voxels.py", "rig.py", "origin.svo.npz", "painted.npz", "painted.png"
SUFFIX, MOVING, VOXEL = "-refined", "-animated", "-voxel"
TEMPLATE = '''"""Edits for {name}. They always start from the clean surface, so this file is the whole recipe."""

import numpy as np


def sculpt(s):
    # s is a palette.mesh.sculpt.Sculpt. Change this file and run `palette asset sculpt` again.
    pass
'''

VOXEL_TEMPLATE = '''"""{name} sculpted in voxels. It always starts from the original octree and its paint."""

from palette.mesh.shapes import ball, block, braid, chain, disc, join, ring, tube


def sculpt(v):
    # v is a palette.mesh.voxels.Voxels. Change this file and run `palette asset voxels` again.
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
    return name.removesuffix(MOVING).removesuffix(SUFFIX).removesuffix(VOXEL)


def _workspace(name):
    folder = WORK / _original(name)
    if not (folder / "base.npz").is_file():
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
    import numpy as np

    from .mesh.clean import clean
    from .mesh.surface import Surface
    from .mesh.views import read_colors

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
    script = folder / "sculpt.py"
    if script.is_file() and not args.fresh:
        print(f"Keeping the edits in {script}. Use --fresh to start over.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if script.is_file():
            script.replace(folder / f"sculpt-{datetime.now():%Y%m%d-%H%M%S}.py")
        if (earlier / "sculpt.py").is_file() and not args.fresh:
            for file in WORK_FILES:
                if (earlier / file).is_file():
                    shutil.copyfile(earlier / file, folder / file)
        else:
            script.write_text(TEMPLATE.format(name=args.name), encoding="utf-8")
    if octree.resolve() != (folder / "origin.svo.npz").resolve():
        shutil.copyfile(octree, folder / "origin.svo.npz")
    shutil.copyfile(source / asset["image"]["path"], folder / "source.png")
    tree = Surface.load(folder / "origin.svo.npz")
    surface = clean(tree.vertices(), np.concatenate(list(tree.triangles())))
    # Brushes select by the colors of the unedited asset.
    original = ASSETS / _original(args.name)
    painted = (original if original.is_dir() else source).glob("*.glb")
    paint = read_colors(next(painted), surface.points)
    np.savez(folder / "base.npz", points=surface.points, faces=surface.faces, paint=paint)
    print(f"Clean surface: {len(surface.points):,} points, {surface.dropped} loose pieces removed")
    (folder / "asset.json").write_text(json.dumps({"name": args.name}), encoding="utf-8")
    sculpt(argparse.Namespace(name=args.name))
    show(argparse.Namespace(name=args.name, view=[], result=False, base=False, voxels=False, size=700, columns=3))
    print(f"Workspace: {folder}")


def sculpt(args):
    import numpy as np

    from .mesh.sculpt import Sculpt

    folder = _workspace(args.name)
    with np.load(folder / "base.npz") as base:
        s = Sculpt(base["points"], base["faces"], base["paint"] if "paint" in base else None)
    start = len(s.points)
    runpy.run_path(str(folder / "sculpt.py"))["sculpt"](s)
    if not np.isfinite(s.points).all() or len(s.points) != len(s.density):
        raise ValueError("The script broke the mesh: points or density values are missing or not finite")
    np.savez(
        folder / "shape.npz",
        points=s.points,
        faces=s.faces,
        density=s.density,
        metal=s.metal,
        rough=s.rough,
        marked=s.marked,
        closeups=np.reshape(s.closeups, (-1, 4)),
        strokes=np.reshape(s.strokes, (-1, 10)),
    )
    reach = np.abs(s.points).max()
    print(f"Sculpted: {len(s.points):,} points, {len(s.points) - start:,} of them new, extent {reach:.2f}")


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
    import numpy as np
    from PIL import Image

    from .mesh.views import painted, shade, sheet

    folder = _workspace(args.name)
    if args.voxels:
        return _show_voxels(folder, args)
    views = [parse_view(v) for v in args.view or ("front", "left", "back")]
    if args.result:
        glb = folder / "result.glb"
        if not glb.is_file():
            raise ValueError("Nothing published yet. Run: palette asset publish")
        points, faces, colors = painted(glb)
    else:
        with np.load(folder / ("base.npz" if args.base else "shape.npz")) as data:
            points, faces, colors = data["points"], data["faces"], None
            marked = data["marked"] if "marked" in data else np.zeros(1)
        if marked.any():
            cyan = np.array([0, 190, 220]) - 190

            def colors(f, w):
                return 190 + (marked[faces[f]] * w).sum(1)[:, None] * cyan

    pictures = [shade(points, faces, v, args.size, colors) for v in views]
    if not args.view:
        with Image.open(folder / "source.png") as image:
            image = image.convert("RGBA")
            canvas = Image.new("RGBA", image.size, "white")
            canvas.alpha_composite(image)
            canvas.thumbnail((args.size, args.size))
            pictures.insert(0, canvas.convert("RGB"))
    out = folder / ("result.png" if args.result else "base.png" if args.base else "shape.png")
    sheet(pictures, min(args.columns, len(pictures)), out)
    print(f"Wrote {out}")


def _show_voxels(folder, args):
    import numpy as np

    from .mesh.views import shade, sheet

    if not (folder / "voxels.npz").is_file():
        raise ValueError("Nothing sculpted yet. Run: palette asset voxels")
    with np.load(folder / "voxels.npz") as data:
        points, faces, rgb = data["points"], data["faces"], data["rgb"].astype(np.float32)

    def colors(f, w):
        return np.einsum("ij,ijk->ik", w, rgb[faces[f]])

    views = [parse_view(v) for v in args.view or ("front", "left", "back")]
    pictures = [shade(points, faces, v, args.size, None if args.clay else colors) for v in views]
    out = folder / "voxels.png"
    sheet(pictures, min(args.columns, len(pictures)), out)
    print(f"Wrote {out}")


def voxels(args):
    """Sculpt shape, color and material in one octree, then make the mesh from it."""
    import time

    import numpy as np

    from .mesh.bake import bake, dense, original_paint, surface_colors
    from .mesh.surface import Surface
    from .mesh.voxels import Voxels, from_surface
    from .mesh.clean import Clean, vertex_normals

    folder, start = _workspace(args.name), time.monotonic()
    script, cache = folder / "voxels.py", folder / "voxels-base.npz"
    if not script.is_file():
        script.write_text(VOXEL_TEMPLATE.format(name=args.name), encoding="utf-8")
    with np.load(folder / "base.npz") as base:
        points, faces = base["points"], base["faces"]
    surface = Clean(points, vertex_normals(points, faces), faces)
    original = ASSETS / _original(_origin(folder))
    paint = original_paint(original / _assets().describe(original.name)["textured"]["path"], surface)
    if cache.is_file():
        v = Voxels.load(cache)
    else:
        print("Filling the octree from the original shape and paint", flush=True)
        v = from_surface(Surface.load(folder / "origin.svo.npz"), surface, paint)
        v.save(cache)
    runpy.run_path(str(script))["sculpt"](v)
    v.prune()
    v.compact()
    v.join()
    levels = np.bincount(v.level[v.alive], minlength=4)
    print(f"{v.alive.sum():,} bricks, per level {levels.tolist()}, {v.memory() / 2**20:.0f} MB, "
          f"{time.monotonic() - start:.0f} s", flush=True)
    if args.publish or args.bake:
        far, count = bake(v, paint, folder / "voxel-result.glb", args.max_faces, args.size)
        print(f"Baked {count:,} triangles. 99% of the surface is within {far:.4f} of the voxels", flush=True)
        if args.publish:
            _add_to_library(folder, _origin(folder), folder / "voxel-result.glb", VOXEL)
        return
    full = dense(v, True)
    rgb = np.rint(surface_colors(v, full.points, paint) * 255).clip(0, 255).astype(np.uint8)
    np.savez(folder / "voxels.npz", points=full.points, faces=full.faces, rgb=rgb)
    print(f"{len(full.faces):,} triangles before reduction, {time.monotonic() - start:.0f} s")


def reduce(surface, density, count):
    """Reduce to `count` triangles, spending about three times more of them where density is 1."""
    import numpy as np
    import pymeshlab
    import trimesh

    meshes = pymeshlab.MeshSet()
    meshes.add_mesh(pymeshlab.Mesh(surface.points.astype(float), surface.faces, v_scalar_array=1 + 9 * density))
    meshes.meshing_decimation_quadric_edge_collapse(
        targetfacenum=count, preserveboundary=True, preservenormal=True, optimalplacement=True,
        qualityweight=bool(np.ptp(density) > 0),  # equal weights become 0/0 and ruin the shape
    )
    mesh = meshes.current_mesh()
    return trimesh.Trimesh(mesh.vertex_matrix(), mesh.face_matrix(), process=False)


def _surface(folder):
    import numpy as np

    from .mesh.clean import Clean, vertex_normals

    with np.load(folder / "shape.npz") as data:
        shape = dict(data)
    materials = {key: shape[key] for key in ("metal", "rough") if key in shape}
    points, faces = shape["points"], shape["faces"]
    return Clean(points, vertex_normals(points, faces), faces, **materials), shape


def _origin(folder):
    return json.loads((folder / "asset.json").read_text(encoding="utf-8"))["name"]


def publish(args):
    import numpy as np
    import torch
    from PIL import Image

    from .images.images import read_record
    from .mesh.paint import load_painter, mesh_for_paint, plain_reference
    from .studio.batches import TEXTURE_SIZE

    folder = _workspace(args.name)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3.6 * 2**30:
        raise ValueError("Painting needs 3.6 GB of free GPU memory. Is the studio building something?")
    surface, shape = _surface(folder)
    faces_wanted = args.max_faces or read_record(ASSETS / _origin(folder) / "asset.json")["options"]["max_faces"]
    density = shape["density"]
    mesh = reduce(surface, density, faces_wanted) if density.any() else mesh_for_paint(surface, faces_wanted)
    with Image.open(folder / "source.png") as image:
        source = image.convert("RGBA")
    print("Painting", flush=True)
    painter = load_painter(TEXTURE_SIZE)
    painter.source, painter.surface = source, surface
    painter.closeups, painter.strokes = shape.get("closeups", ()), shape.get("strokes", ())
    with torch.no_grad():
        painted = painter(mesh=mesh, image=plain_reference(source))
    painted.visual.material.image.convert("RGB").save(folder / "painted.png")
    # trimesh keeps the UV origin at the bottom left.
    uv = np.asarray(painted.visual.uv) * [1, -1] + [0, 1]
    positions = np.asarray(painted.vertices, np.float32)
    np.savez(folder / "painted.npz", positions=positions, faces=painted.faces, uv=uv.astype(np.float32))
    # Give the painter's memory back before the maps are baked.
    del painter, painted, mesh, surface, shape
    gc.collect()
    torch.cuda.empty_cache()
    texture(args)


def texture(args):
    import numpy as np
    from PIL import Image

    from .mesh.finish import ORM_MAP, save_painted
    from .mesh.occlusion import spread
    from .mesh.texture import Texture

    folder = _workspace(args.name)
    if not (folder / "painted.npz").is_file():
        raise ValueError(f"{args.name} has not been painted yet. Run: palette asset publish {args.name}")
    surface, _ = _surface(folder)
    with np.load(folder / "painted.npz") as data:
        mesh = data["positions"], np.asarray(data["faces"], np.int64), data["uv"]
    with Image.open(folder / "painted.png") as image:
        pixels = np.asarray(image.convert("RGB"), np.float32) / 255
    orm = spread(surface.orm(), surface.points, *mesh, len(pixels))
    script, height = folder / "texture.py", None
    if script.is_file():
        t = Texture(pixels, *mesh, orm)
        runpy.run_path(str(script))["texture"](t)
        pixels, orm, height = t.finish()
        if not np.isfinite(pixels).all() or not np.isfinite(orm).all():
            raise ValueError("The texture script produced values that are not finite")
    step = max(len(orm) // ORM_MAP, 1)
    orm = orm[: len(orm) // step * step].reshape(ORM_MAP, step, ORM_MAP, step, 3).mean((1, 3))
    image = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
    save_painted(folder / "result.glb", surface, *mesh, image, orm=orm, height=height)
    if not args.draft:
        _add_to_library(folder, _origin(folder), folder / "result.glb", SUFFIX)
    show(argparse.Namespace(name=args.name, view=[], result=True, base=False, voxels=False, size=700, columns=2))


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
    # The voxel sculpture is the most finished one.
    made = [folder / file for file in ("voxel-result.glb", "result.glb") if (folder / file).is_file()]
    if made:
        model = made[0]
    else:
        model = ASSETS / _origin(folder) / _assets().describe(_origin(folder))["textured"]["path"]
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


def _add_to_library(folder, origin, glb, suffix):
    from .images.images import digest, read_record, save_record
    from .mesh.preview import render_textured
    from .studio.batches import filenames

    options = read_record(ASSETS / origin / "asset.json")["options"]
    root, name = ASSETS.resolve(), _original(origin) + suffix
    names, staged = filenames(name), root / ".work" / f"{name}-{secrets.token_hex(3)}"
    (staged / "work").mkdir(parents=True)
    shutil.copyfile(glb, staged / names["textured"])
    shutil.copyfile(folder / "source.png", staged / names["image"])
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
    q = actions.add_parser("open", help="prepare a workspace with the clean, full-detail shape")
    q.add_argument("name")
    q.add_argument("--fresh", action="store_true", help="start over without the earlier edits")
    q.set_defaults(run=open_asset)
    q = actions.add_parser("sculpt", help="apply the workspace's sculpt.py to the clean shape")
    q.add_argument("name")
    q.set_defaults(run=sculpt)
    q = actions.add_parser("show", help="draw the shape with coordinates on the borders")
    q.add_argument("name")
    q.add_argument("--view", action="append", default=[], help="front, back, left, right, top or YAW,PITCH,X,Y,Z,SPAN")
    q.add_argument("--base", action="store_true", help="show the shape before the edits")
    q.add_argument("--result", action="store_true", help="show the published, painted model")
    q.add_argument("--voxels", action="store_true", help="show the voxel sculpture")
    q.add_argument("--clay", action="store_true", help="show the voxel sculpture without its colors")
    q.add_argument("--size", type=int, default=700)
    q.add_argument("--columns", type=int, default=3)
    q.set_defaults(run=show)
    q = actions.add_parser("texture", help="apply texture.py to the painted model and publish it, without the GPU")
    q.add_argument("name")
    q.add_argument("--draft", action="store_true", help="only write result.glb in the workspace")
    q.set_defaults(run=texture)
    q = actions.add_parser("publish", help=f"reduce, paint and add the result to the library as NAME{SUFFIX}")
    q.add_argument("name")
    q.add_argument("--max-faces", type=int, help="triangle target (default: the asset's own)")
    q.set_defaults(run=publish, draft=False)
    q = actions.add_parser("animate", help=f"apply rig.py and add the moving model to the library as NAME{MOVING}")
    q.add_argument("name")
    q.add_argument("--draft", action="store_true", help="only write animated.glb in the workspace")
    q.set_defaults(run=animate)
    q = actions.add_parser("voxels", help="apply voxels.py: shape, color and material in one octree")
    q.add_argument("name")
    q.add_argument("--bake", action="store_true", help="also make voxel-result.glb in the workspace")
    q.add_argument("--publish", action="store_true", help=f"bake it and add it to the library as NAME{VOXEL}")
    q.add_argument("--max-faces", type=int, default=100_000)
    q.add_argument("--size", type=int, default=4096, help="texture size")
    q.set_defaults(run=voxels)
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
    except (OSError, ValueError, KeyError) as exc:
        print(f"palette asset: {exc}", file=sys.stderr)
        return 1
    return 0
