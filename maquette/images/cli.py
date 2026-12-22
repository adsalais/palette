"""Command line entry points for image generation and editing."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from . import backend, runner
from .models import MODELS
from .images import opened, read_record
from .workflow import LOW_RAM_GIB, PROFILES, load_jobs, load_workflow, report_path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="maquette image", description="Generate or edit PNGs for manual review.")
    subs = p.add_subparsers(dest="action", required=True)
    setup = subs.add_parser("setup", help="build the pinned stable-diffusion.cpp CLI")
    setup.add_argument("--cpu", action="store_true", help="build without CUDA")
    setup.add_argument("--parallel", type=int, default=2, help="compiler processes (default 2)")
    probe = subs.add_parser("probe", help="inspect NVIDIA memory, system RAM and sd-cli flags")
    probe.add_argument("--cpu", action="store_true", help="skip the NVIDIA check")
    smoke = subs.add_parser("smoke", help="generate one image, repeat it warm and edit the result")
    smoke.add_argument("--model", choices=MODELS, default="klein-q4")
    smoke.add_argument("--profile", choices=PROFILES, default="low")
    smoke.add_argument("--output", type=Path, default=Path("output/smoke"))
    subs.add_parser("models", help="list model components, sizes and defaults")
    examples = subs.add_parser("examples", help="copy bundled examples to a new directory")
    examples.add_argument("--output", type=Path, default=Path("examples"))
    fetch = subs.add_parser("fetch", help="download and verify the selected weights")
    fetch.add_argument("--verify-only", action="store_true", help="verify local files without downloading")
    target = fetch.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", choices=MODELS)
    target.add_argument("--config", type=Path)
    target.add_argument("--all", action="store_true", help="select every model")
    run = argparse.ArgumentParser(add_help=False)
    for sub in (probe, run, smoke):
        sub.add_argument("--sd-cli", help="path to sd-cli (also MAQUETTE_SD_CLI)")
    for sub in (fetch, run, smoke):
        sub.add_argument(
            "--weights", type=Path, default=Path("weights"), help="model root (default weights/)"
        )
    for sub in (fetch, run):
        sub.add_argument(
            "--dry-run", action="store_true", help="print the plan without downloads or writes"
        )
    run.add_argument("--config", type=Path, help="YAML file, CLI settings override every job")
    for sub in (run, probe):
        sub.add_argument("--report", help="append one JSON Lines row per attempted trial (.jsonl)")
    run.add_argument("--download", action="store_true", help="fetch and verify the required weights first")
    run.add_argument(
        "--keep-going",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="continue other jobs after a generation failure",
    )
    options = run.add_argument_group("job overrides")

    def option(*names, **kwargs):
        options.add_argument(*names, default=argparse.SUPPRESS, **kwargs)

    option("--name", help="filename stem")
    option("--model", choices=MODELS, help="Klein 4B diffusion checkpoint")
    option("-p", "--prompt", help="description or edit instruction")
    option("--size", type=int, help="square side in pixels, multiple of 16")
    option("--seed", type=int, help="starting seed (default 42)")
    option("--count", type=int, help="candidates per model load (default 1)")
    option("--steps", type=int, help="denoising iterations, default depends on the model")
    option("--cfg", type=float, help="guidance scale, default depends on the model")
    option("--profile", choices=PROFILES, help="device placement")
    option("--ram-gib", type=float, help="host weight budget in GiB, 0 for automatic")
    option(
        "--low-ram",
        action=argparse.BooleanOptionalAction,
        help=f"cap managed host weights at {LOW_RAM_GIB} GiB or a smaller explicit budget",
    )
    option("--cache", action=argparse.BooleanOptionalAction, help="reuse compatible models in this run")
    option(
        "--sequential",
        action=argparse.BooleanOptionalAction,
        help="one candidate per call with successive seeds",
    )
    option("--chunk-size", type=int, help="maximum images per engine call, 0 uses the full batch")
    option(
        "--auto-split",
        action=argparse.BooleanOptionalAction,
        help="halve a failed chunk on explicit out-of-memory errors",
    )
    option("--reference-size", type=int, help="longest input edge, default output size, 0 keeps original")
    option("--vram-gib", type=float, help="managed GPU budget (default 5 GiB)")
    option(
        "--measure", action=argparse.BooleanOptionalAction, help="sample total GPU 0 memory via nvidia-smi"
    )
    option("--tile-vae", action=argparse.BooleanOptionalAction, help="VAE tiling (default enabled)")
    option("--threads", type=int, help="CPU threads, otherwise chosen by sd-cli")
    option("--mask", help="grayscale PNG for compositing, white accepts changes")
    option("--output", help="root for PNGs, JSON and review sheets")
    generate = subs.add_parser(
        "run",
        parents=[run],
        help="generate one batch or run a YAML workflow",
        description="Default generation uses klein-q4, 512 pixels, balanced and output/.",
    )
    generate.add_argument("--reference", default=argparse.SUPPRESS, help="source image for a Klein edit")
    edit = subs.add_parser(
        "edit",
        parents=[run],
        help="edit a selected image using a text instruction",
        description="Supply -p or an edit workflow. Without YAML, use the saved model and "
        "size (fallback klein-q4, 512 pixels), low memory profile and output/edits/.",
    )
    edit.add_argument("reference", metavar="IMAGE", help="the image to edit, kept unchanged")
    return p


def edit_defaults(reference: str) -> dict:
    """Reuse only known settings from a saved result. Never inherit paths or prompts."""
    settings = {"profile": "low", "output": "output/edits", "name": "edit"}
    source = Path(reference).expanduser().resolve()
    info = read_record(source.with_suffix(".json"))
    if isinstance(info, dict) and isinstance(info.get("model"), str) and info["model"] in MODELS:
        settings["model"] = info["model"]
        size = info.get("size")
        if type(size) is int and 0 < size <= 4096 and size % 16 == 0 and source.is_file():
            with opened(source) as image:
                if image.size == (size, size):
                    settings["size"] = size
    return settings


def fetch_models(names, root: Path, dry_run: bool, verify_only=False) -> None:
    files = dict.fromkeys(file for name in names for file in MODELS[name].files)
    print(f"{len(files)} distinct files, {sum(f.gb for f in files):.2f} GB total on disk")
    for file in files:
        print(f"  {file.repo}/{file.filename} ({file.gb:g} GB)", flush=True)
        if not dry_run:
            if verify_only:
                file.verify(root / file.filename)
                print("Verified", file.filename)
            else:
                file.fetch(root)


def main(argv=None) -> int:
    args = vars(parser().parse_args(argv))
    action = args.pop("action")
    try:
        if action == "setup":
            backend.setup(**args)
        elif action == "probe":
            backend.probe(
                backend.executable(args["sd_cli"]),
                args["cpu"],
                report=report_path(args["report"], Path.cwd()),
            )
        elif action == "smoke":
            runner.smoke(backend.executable(args.pop("sd_cli")), **args)
        elif action == "examples":
            folder = Path(__file__).parent / "examples"
            if not folder.exists():
                folder = folder.parents[2] / "tests/images/examples"
            shutil.copytree(folder, args["output"])
        elif action == "models":
            for key, model in MODELS.items():
                print(f"{key} (generation + instruction editing, {model.steps} steps, CFG {model.cfg:g})")
                for file in model.files:
                    print(f"  {file.filename}  {file.gb:g} GB")
        elif action == "fetch":
            if args["config"]:
                names = [job.model for job in load_jobs(args["config"], {})]
            else:
                names = list(MODELS) if args["all"] else [args["model"]]
            fetch_models(names, args["weights"], args["dry_run"], args["verify_only"])
        elif action in ("run", "edit"):
            binary = backend.executable(args.pop("sd_cli"))
            weights = args.pop("weights")
            dry = args.pop("dry_run")
            download = args.pop("download")
            keep = args.pop("keep_going")
            config = args.pop("config")
            report = report_path(args.pop("report"), Path.cwd())
            if action == "edit" and config is None:
                args = edit_defaults(args["reference"]) | args
            workflow = load_workflow(config, args)
            report = report or workflow.report
            if workflow.action == "probe":
                if download or keep is not None:
                    raise ValueError("A hardware probe has no model downloads or job sequence")
                backend.probe(binary, workflow.cpu, report=report, dry_run=dry)
                return 0
            jobs = workflow.jobs
            if keep is None:
                keep = workflow.continue_on_error
            if not dry and shutil.which(binary) is None:
                raise RuntimeError(f"{binary} missing. Run maquette image setup or specify --sd-cli PATH.")
            if download:
                fetch_models([job.model for job in jobs], weights, dry)
            return runner.run(
                jobs,
                binary,
                weights,
                dry_run=dry,
                keep_going=keep,
                isolate_jobs=workflow.isolate_jobs,
                benchmark=workflow.benchmark,
                report=report,
            )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        print(f"maquette image: {exc}", file=sys.stderr)
        return 1
    return 0


def entrypoint():
    raise SystemExit(main())
