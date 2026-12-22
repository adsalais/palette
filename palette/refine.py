"""Commands for reshaping a finished asset from a script: find, open, sculpt, show, publish."""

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
SUFFIX = "-refined"
TEMPLATE = '''"""Edits for {name}. They always start from the clean surface, so this file is the whole recipe."""

import numpy as np


def sculpt(s):
    # s is a palette.mesh.sculpt.Sculpt. Change this file and run `palette asset sculpt` again.
    pass
'''


def _assets():
    from .studio.batches import Batches

    return Batches(ASSETS.resolve())


def _workspace(name):
    folder = WORK / name.removesuffix(SUFFIX)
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

    asset = _assets().describe(args.name)
    source = ASSETS / args.name
    folder = WORK / args.name.removesuffix(SUFFIX)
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
            shutil.copyfile(earlier / "sculpt.py", script)
        else:
            script.write_text(TEMPLATE.format(name=args.name), encoding="utf-8")
    if octree.resolve() != (folder / "origin.svo.npz").resolve():
        shutil.copyfile(octree, folder / "origin.svo.npz")
    shutil.copyfile(source / asset["image"]["path"], folder / "source.png")
    tree = Surface.load(folder / "origin.svo.npz")
    surface = clean(tree.vertices(), np.concatenate(list(tree.triangles())))
    np.savez(folder / "base.npz", points=surface.points, faces=surface.faces)
    print(f"Clean surface: {len(surface.points):,} points, {surface.dropped} loose pieces removed")
    (folder / "asset.json").write_text(json.dumps({"name": args.name}), encoding="utf-8")
    sculpt(argparse.Namespace(name=args.name))
    show(argparse.Namespace(name=args.name, view=[], result=False, base=False, size=700, columns=3))
    print(f"Workspace: {folder}")


def sculpt(args):
    import numpy as np

    from .mesh.sculpt import Sculpt

    folder = _workspace(args.name)
    with np.load(folder / "base.npz") as base:
        s = Sculpt(base["points"], base["faces"])
    start = len(s.points)
    runpy.run_path(str(folder / "sculpt.py"))["sculpt"](s)
    if not np.isfinite(s.points).all() or len(s.points) != len(s.density):
        raise ValueError("The script broke the mesh: points or density values are missing or not finite")
    np.savez(
        folder / "shape.npz",
        points=s.points,
        faces=s.faces,
        density=s.density,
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
    views = [parse_view(v) for v in args.view or ("front", "left", "back")]
    if args.result:
        glb = folder / "result.glb"
        if not glb.is_file():
            raise ValueError("Nothing published yet. Run: palette asset publish")
        points, faces, colors = painted(glb)
    else:
        with np.load(folder / ("base.npz" if args.base else "shape.npz")) as data:
            points, faces, colors = data["points"], data["faces"], None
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


def reduce(surface, density, count):
    """Reduce to `count` triangles, spending about three times more of them where density is 1."""
    import pymeshlab
    import trimesh

    meshes = pymeshlab.MeshSet()
    meshes.add_mesh(pymeshlab.Mesh(surface.points.astype(float), surface.faces, v_scalar_array=1 + 9 * density))
    meshes.meshing_decimation_quadric_edge_collapse(
        targetfacenum=count, preserveboundary=True, preservenormal=True, optimalplacement=True, qualityweight=True
    )
    mesh = meshes.current_mesh()
    return trimesh.Trimesh(mesh.vertex_matrix(), mesh.face_matrix(), process=False)


def publish(args):
    import numpy as np
    import torch
    from PIL import Image

    from .images.images import digest, read_record, save_record
    from .mesh.clean import Clean, vertex_normals
    from .mesh.paint import export_painted, load_painter, mesh_for_paint, plain_reference
    from .mesh.preview import render_textured
    from .studio.batches import TEXTURE_SIZE, filenames

    folder = _workspace(args.name)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3.6 * 2**30:
        raise ValueError("Painting needs 3.6 GB of free GPU memory. Is the studio building something?")
    origin = json.loads((folder / "asset.json").read_text(encoding="utf-8"))["name"]
    options = read_record(ASSETS / origin / "asset.json")["options"]
    with np.load(folder / "shape.npz") as data:
        points, faces, density = data["points"], data["faces"], data["density"]
        closeups, strokes = (data[key] if key in data else () for key in ("closeups", "strokes"))
    surface = Clean(points, vertex_normals(points, faces), faces, 0, 0)
    faces_wanted = args.max_faces or options["max_faces"]
    mesh = reduce(surface, density, faces_wanted) if density.any() else mesh_for_paint(surface, faces_wanted)
    with Image.open(folder / "source.png") as image:
        source = image.convert("RGBA")
    reference = plain_reference(source)
    print("Painting", flush=True)
    painter = load_painter(TEXTURE_SIZE)
    painter.source, painter.closeups, painter.strokes = source, closeups, strokes
    textured = painter(mesh=mesh, image=reference)
    export_painted(folder / "result.glb", surface, textured)

    root, name = ASSETS.resolve(), origin.removesuffix(SUFFIX) + SUFFIX
    names, staged = filenames(name), root / ".work" / f"{name}-{secrets.token_hex(3)}"
    (staged / "work").mkdir(parents=True)
    shutil.copyfile(folder / "result.glb", staged / names["textured"])
    shutil.copyfile(folder / "source.png", staged / names["image"])
    render_textured(staged / names["textured"], staged / names["preview"])
    for file in ("sculpt.py", "origin.svo.npz"):
        shutil.copyfile(folder / file, staged / "work" / file)
    dest = root / name
    tags = read_record(dest / "asset.json").get("tags", []) if dest.is_dir() else ["refined"]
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
    show(argparse.Namespace(name=args.name, view=[], result=True, base=False, size=700, columns=2))
    print(f"Published {name} with {len(mesh.faces):,} triangles")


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
    q.add_argument("--size", type=int, default=700)
    q.add_argument("--columns", type=int, default=3)
    q.set_defaults(run=show)
    q = actions.add_parser("publish", help=f"reduce, paint and add the result to the library as NAME{SUFFIX}")
    q.add_argument("name")
    q.add_argument("--max-faces", type=int, help="triangle target (default: the asset's own)")
    q.set_defaults(run=publish)
    # A view can start with a minus sign, which argparse would take for an option.
    argv = re.sub(r"--view\0(?=-)", "--view=", "\0".join(argv)).split("\0") if argv else argv
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"palette asset: {exc}", file=sys.stderr)
        return 1
    return 0
