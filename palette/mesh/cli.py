"""Generate Hunyuan3D latents, decode sparse octrees and render previews."""

import argparse
import json
import sys
from pathlib import Path

from . import pipeline
from .lod import lod_resolutions
from .metrics import measure
from .models import MODELS


def positive(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return v


def fraction(s):
    value = float(s)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return value


def reconstruction_option(parser):
    parser.add_argument(
        "--reconstruction",
        choices=["guided", "midpoint"],
        default="guided",
        help="how to place vertices when offset bits are zero (default: guided)",
    )


def parse(argv=None):
    cli = argparse.ArgumentParser(
        prog="palette mesh",
        description=__doc__,
        epilog="Use --config FILE for YAML settings and --dry-run to inspect jobs.",
    )
    commands = cli.add_subparsers(dest="action", required=True)
    examples = commands.add_parser("examples", help="copy the bundled workflows and sample image")
    examples.add_argument(
        "--output", type=Path, default=Path("examples"), help="new directory (default: examples)"
    )
    commands.add_parser("setup", help="fetch the two pinned Tencent source trees with Git")
    p = commands.add_parser("query", help="query a voxel or a model-space point in a saved octree")
    p.add_argument("tree", type=Path)
    reconstruction_option(p)
    query = p.add_mutually_exclusive_group(required=True)
    query.add_argument("--cell", nargs=3, type=int, metavar=("X", "Y", "Z"))
    query.add_argument("--point", nargs=3, type=float, metavar=("X", "Y", "Z"))
    for action, help_text in [
        ("repack", "write a smaller copy of saved octrees without inference"),
        ("probe", "test tiny FP16, FP4 and FP8 layers without checkpoints"),
        ("run", "generate the entire batch, unload diffusion, then decode"),
        ("encode", "image(s) to reusable raw latents"),
        ("decode", "latent file(s) to sparse octrees and preview"),
        ("demo", "exercise extraction, storage and preview without weights"),
        ("paint", "paint existing octrees, bake surface colors and export GLB"),
        ("upgrade", "upgrade legacy surface trees to solid octrees in place without weights"),
        ("export", "reconstruct a PLY and PNG from saved octree(s) without weights"),
        ("lod", "build coarser game meshes from saved octrees on the CPU"),
    ]:
        p = commands.add_parser(action, help=help_text)
        if action not in ("demo", "probe"):
            p.add_argument("inputs", nargs="+", type=Path, help="files or flat directories")
        if action in ("run", "decode", "demo", "export", "paint", "lod"):
            reconstruction_option(p)
        if action == "export":
            p.add_argument(
                "--output", type=Path, help="write PNG and PLY below this root instead of beside the tree"
            )
        if action in ("export", "upgrade"):
            continue
        p.add_argument("--report", type=Path, help="append timing, memory and outcomes to JSON Lines")
        p.add_argument(
            "--continue-on-error",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="try subsequent YAML jobs after failure and exit nonzero at the end",
        )
        if action == "probe":
            p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
            p.add_argument("--fused", action=argparse.BooleanOptionalAction, default=False)
            continue
        p.add_argument(
            "--force",
            action=argparse.BooleanOptionalAction,
            help="regenerate matching output paths",
            default=False,
        )
        if action in ("run", "decode", "demo", "lod"):
            if action == "lod":
                p.add_argument("-r", "--resolution", type=positive, nargs="+", help="coarser grid sizes")
                p.add_argument("--output", type=Path, default=Path("assets/lod"))
            else:
                group = p.add_mutually_exclusive_group()
                group.add_argument(
                    "--lod", type=positive, nargs="+", help="coarser grids from the largest target"
                )
                group.add_argument("--no-lod", dest="lod", action="store_const", const=None)
            p.add_argument(
                "--simplify",
                type=fraction,
                default=1.0,
                metavar="FRACTION",
                help="fraction of triangles to keep at the finest requested LOD (0 < fraction <= 1, default 1)",
            )
            p.add_argument(
                "--simplify-factor",
                type=fraction,
                default=1.0,
                metavar="FACTOR",
                help="multiply the keep fraction by this for each coarser requested LOD (0 < factor <= 1, default 1)",
            )
            p.add_argument(
                "--simplify-mode",
                choices=["independent", "progressive"],
                default="independent",
                help="reduce each grid independently or simplify the preceding LOD to the current budget",
            )
            p.add_argument(
                "--vertex-placement",
                choices=["edge", "optimal"],
                default="edge",
                help="place merged vertices along their edge or fit nearby surface planes in 3D",
            )
            p.add_argument(
                "--protect-features",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="penalize collapses across changes in normals and vertex colors",
            )
            p.add_argument(
                "--optimize-triangles",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="favor compact triangles and improve diagonals on flat patches",
            )
            p.add_argument(
                "--optimize-uv",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="group faces into projected UV charts for LOD baking",
            )
            p.add_argument(
                "--lod-texture",
                choices=["auto", "paint", "voxel", "none"],
                default="auto",
                help="LOD color source, auto uses the original Paint GLB when baking if available",
            )
            p.add_argument(
                "--protect-thin",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="keep separate sheets when a coarse LOD has ambiguous face signs",
            )
            p.add_argument(
                "--lod-previews",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="render a PNG of each coarse mesh",
            )
            p.add_argument(
                "--normal-map",
                type=int,
                default=0,
                help="also export GLBs with baked normals, size in pixels at the finest LOD (0 disables)",
            )
            if action == "lod":
                continue
        if action in ("run", "decode", "paint", "repack"):
            p.add_argument(
                "--rgb565",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="store painted surface RGB in 16 bits per leaf (lossy)",
            )
        if action in ("run", "decode", "demo", "repack"):
            p.add_argument(
                "--offset-bits",
                type=int,
                choices=[0, 6, 8],
                default=None if action == "repack" else 8,
                help="vertex offset bits per axis, 0 infers positions from the saved tree",
            )
            p.add_argument(
                "--compression",
                choices=["deflate", "zstd", "zstd-fast"],
                default="deflate",
                help="archive compression, Zstandard requires the storage extra",
            )
        if action == "repack":
            p.add_argument("--output", type=Path, required=True)
            continue
        if action in ("run", "decode", "paint"):
            if action != "paint":
                p.add_argument(
                    "--texture",
                    action=argparse.BooleanOptionalAction,
                    default=False,
                    help="paint all target trees after unloading the VAE",
                )
            p.add_argument("--references", type=Path, help="original image directory (inferred for run)")
            p.add_argument("--size", type=int, choices=[512, 1024, 2048], default=512, help="texture size")
            p.add_argument(
                "--store-voxel-colors",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="also store RGB in the octree for full-resolution previews and PLYs (default off)",
            )
            p.add_argument(
                "--remove-light",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="remove shadows from the reference first; can shift its colors (default off)",
            )
            p.add_argument(
                "--max-faces", type=positive, default=60000, help="triangle target for the painted copy"
            )
        if action == "paint":
            continue
        p.add_argument("--output", type=Path, default=Path("assets"))
        if action != "demo":
            p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
            p.add_argument(
                "--weights", type=Path, help="local folder with official config.yaml and model.fp16.*"
            )
        if action in ("run", "encode"):
            p.add_argument("--model", choices=MODELS, required=True)
            p.add_argument(
                "--pack-cache",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="reuse packed denoiser weights on disk",
            )
            p.add_argument(
                "--cache-dir",
                type=Path,
                default=Path.home() / ".cache" / "hy3d",
                help="folder for packed weights",
            )
            p.add_argument(
                "--fused",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="use experimental Triton weight expansion on CUDA",
            )
            p.add_argument(
                "--quant", metavar="{fp4,fp8,both}", help="defaults to fp8 for 2.0/2.1, ignored by Mini"
            )
            p.add_argument("--steps", type=positive, default=30)
            p.add_argument(
                "--remove-background",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="isolate the subject of images without transparency before generating shapes",
            )
            p.add_argument("--seed", type=int, default=42)
            p.add_argument(
                "--cpu-conditioner",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="run the image encoder on CPU",
            )
        if action in ("run", "decode", "demo"):
            p.add_argument(
                "-r",
                "--resolution",
                type=positive,
                nargs="+",
                default=[128],
                help="one or more grid sizes, default 128",
            )
            p.add_argument(
                "--preview",
                type=int,
                default=128,
                help="first preview resolution (default 128, 0 to disable)",
            )
            p.add_argument("--seed-grid", type=int, default=64, help="coarsest search scale, 8..128")
            p.add_argument(
                "--mesh",
                action=argparse.BooleanOptionalAction,
                default=False,
                help="also save binary PLY at target resolutions",
            )
            if action != "demo":
                p.add_argument(
                    "--chunk", type=positive, default=4096, help="max query points per decoder forward"
                )
    args = cli.parse_args(argv)
    if args.action in ("encode", "run"):
        if args.model == "mini":
            args.quant = None
            args.fused = False
        elif args.quant not in (None, "fp4", "fp8", "both"):
            cli.error("--quant must be fp4, fp8 or both")
    if args.action == "paint" or (args.action == "decode" and args.texture):
        if not args.references:
            cli.error("painting existing files requires --references DIR")
    if hasattr(args, "normal_map") and args.normal_map not in (0, 64, 128, 256, 512, 1024, 2048, 4096):
        cli.error("--normal-map must be 0 or a power of two from 64 to 4096")
    if getattr(args, "lod_texture", None) == "paint" and not args.normal_map:
        cli.error("--lod-texture paint needs --normal-map to set the LOD atlas size")
    if args.action == "lod":
        if args.resolution and any(not 8 <= n <= 512 for n in args.resolution):
            cli.error("LOD target resolutions must be in 8..512")
    elif hasattr(args, "resolution"):
        if not 8 <= args.seed_grid <= 128:
            cli.error("--seed-grid must be between 8 and 128")
        pipeline.resolutions(args)
        if args.lod:
            lod_resolutions(max(args.resolution), args.lod)
        elif (
            args.normal_map
            or args.simplify != 1
            or args.simplify_factor != 1
            or args.simplify_mode != "independent"
            or args.vertex_placement != "edge"
            or args.protect_features
            or args.optimize_triangles
            or args.optimize_uv
            or args.lod_texture != "auto"
        ):
            cli.error("LOD settings need --lod target resolutions")
    return args


def jobs(argv):
    from .workflow import options, read_jobs

    flags = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    flags.add_argument("--config", type=Path)
    flags.add_argument("--dry-run", action="store_true")
    controls, rest = flags.parse_known_args(argv)
    path = controls.config
    if path:
        jobs = [parse(options(job, path.resolve().parent, rest)) for job in read_jobs(path)]
    else:
        jobs = [parse(rest)]
    return jobs, controls.dry_run


def main(argv=None):
    workflow, dry_run = jobs(argv)
    failures = []
    for index, args in enumerate(workflow, 1):
        if dry_run:
            print(json.dumps(vars(args), default=str, indent=2))
            continue
        try:
            with measure(args, "job", gpu=False, job=index, action=args.action):
                if len(workflow) > 1 and args.action in ("run", "decode", "paint", "probe"):
                    pipeline.isolated(pipeline.execute, args)
                else:
                    pipeline.execute(args)
        except Exception as exc:
            if not getattr(args, "continue_on_error", False):
                raise
            print(f"Job {index} failed: {exc}", file=sys.stderr)
            failures.append(str(index))
    if failures:
        raise RuntimeError(f"Failed jobs: {', '.join(failures)}. Completed outputs are still available.")


def entrypoint(argv=None):
    """Report command errors consistently for every launcher."""
    try:
        main(argv)
    except (ValueError, RuntimeError, FileNotFoundError, ModuleNotFoundError) as exc:
        sys.exit(f"palette mesh: {exc}")
