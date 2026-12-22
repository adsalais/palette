"""Translate safe YAML job definitions to the same options used by the CLI."""

from pathlib import Path
from shutil import copyfile

import yaml


def copy_examples(destination):
    """Copy the bundled workflows out of the installation before running them."""
    package = Path(__file__).resolve().parent
    source = package / "examples"
    if not source.is_dir():  # Editable checkout
        source = package.parents[1] / "tests/mesh/examples"
    try:
        destination.mkdir(parents=True)
    except FileExistsError as exc:
        raise ValueError(f"{destination} already exists. Choose a new directory with --output.") from exc
    for path in [*source.glob("*.yaml"), source / "vase.png"]:
        copyfile(path, destination / path.name)
    print(f"Copied workflows and sample image to {destination}")


class ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if any(not isinstance(key, str) for key in result):
            raise ValueError(f"Expected string keys near line {node.start_mark.line + 1}")
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML keys near line {node.start_mark.line + 1}")
        return result


def read_jobs(path):
    try:
        config = yaml.load(path.read_text(encoding="utf-8"), Loader=ConfigLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Expected a mapping of workflow options")
    jobs = config.pop("jobs", [{}])
    if not isinstance(jobs, list) or not jobs or not all(isinstance(j, dict) for j in jobs):
        raise ValueError("jobs must be a nonempty list of mappings")
    return [config | job for job in jobs]


def options(job, base, cli_args):
    """Use argparse for choices, conversions and action-specific restrictions.

    Paths in the file are relative to that file. Keep input paths separate so
    positional CLI arguments can replace them without being swallowed by -r.
    """
    job = job.copy()
    cli_args = list(cli_args)
    actions = {
        "examples",
        "repack",
        "probe",
        "run",
        "encode",
        "decode",
        "paint",
        "demo",
        "export",
        "lod",
        "query",
        "upgrade",
        "setup",
    }
    explicit = cli_args.pop(0) if cli_args and cli_args[0] in actions else None
    action = job.pop("action", explicit or "run")
    if explicit and explicit != action:
        raise ValueError(f"CLI action {explicit} conflicts with YAML action {action}")
    if not isinstance(action, str) or not action.isidentifier():
        raise ValueError("Expected a command name in action")

    # YAML workflows write compact trees by default. Keep direct CLI defaults
    # and explicit job or command-line overrides intact.
    if action in {"run", "decode", "demo", "repack"}:
        job.setdefault("offset_bits", 0)

    def path(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a path, got {value!r}")
        return (base / value).resolve()

    files = job.pop("inputs", [])
    if isinstance(files, str):
        files = [files]
    if not isinstance(files, list):
        raise ValueError("inputs must be a path or a list of paths")
    if files and action in ("demo", "probe", "setup", "query", "examples"):
        raise ValueError(f"{action} does not accept inputs")
    if isinstance(job.get("texture"), dict):
        texture = job.pop("texture")
        if (
            texture.keys() - {"size", "max_faces", "references", "store_voxel_colors", "remove_light"}
            or job.keys() & texture.keys()
        ):
            raise ValueError("Unknown or duplicate texture option")
        job.update(texture, texture=True)

    result = []
    if action == "query":
        if "tree" in job:
            files = [job.pop("tree")]
        if "--cell" in cli_args or "--point" in cli_args:
            job.pop("cell", None)
            job.pop("point", None)
    for key, value in job.items():
        flag = "--" + key.replace("_", "-")
        if (
            key
            in {
                "lod",
                "normal_map",
                "simplify",
                "simplify_factor",
                "simplify_mode",
                "vertex_placement",
                "protect_features",
                "protect_thin",
                "optimize_triangles",
                "optimize_uv",
                "lod_texture",
                "lod_previews",
            }
            and "--no-lod" in cli_args
        ):
            continue
        if key == "lod" and value is False:
            continue
        if key in {
            "protect_thin",
            "protect_features",
            "optimize_triangles",
            "optimize_uv",
            "store_voxel_colors",
            "lod_previews",
            "rgb565",
            "remove_background",
            "remove_light",
            "mesh",
            "force",
            "cpu_conditioner",
            "texture",
            "pack_cache",
            "fused",
            "continue_on_error",
        }:
            if type(value) is not bool:
                raise ValueError(f"{key} must be true or false")
            result.append(flag if value else "--no-" + flag[2:])
        elif key in {"weights", "output", "references", "cache_dir", "report"}:
            result.append(f"{flag}={path(value)}")
        elif key in {"simplify", "simplify_factor"} and type(value) in (float, int):
            result.append(f"{flag}={value}")
        elif key in {"cell", "point", "resolution", "lod"}:
            values = value if isinstance(value, list) else [value]
            kinds = (int, float) if key == "point" else (int,)
            if not values or not all(type(v) in kinds for v in values):
                raise ValueError(f"Invalid numbers for {key}")
            result.extend([flag, *map(str, values)])
        elif key in {
            "offset_bits",
            "seed",
            "steps",
            "chunk",
            "seed_grid",
            "preview",
            "size",
            "max_faces",
            "normal_map",
        }:
            if type(value) is not int:
                raise ValueError(f"{key} must be an integer")
            result.append(f"{flag}={value}")
        elif key in {
            "compression",
            "model",
            "quant",
            "device",
            "reconstruction",
            "simplify_mode",
            "vertex_placement",
            "lod_texture",
        } and type(value) in (
            str,
            float,
        ):
            result.append(f"{flag}={value}")
        else:
            raise ValueError(f"Unknown or invalid YAML setting: {key}")
    # Insert positional CLI paths before config options, especially multi-value options.
    pos = 0
    while pos < len(cli_args) and not cli_args[pos].startswith("-"):
        pos += 1
    paths = cli_args[:pos] or [str(path(f)) for f in files]
    return [action, *paths, *result, *cli_args[pos:]]
