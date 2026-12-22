"""Validate all jobs before launching the first model."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
import re

import yaml

from .models import MODELS

SIZES = (512, 640, 768)
MAX_BATCH = 64
LOW_RAM_GIB = 4


@dataclass(frozen=True)
class Job:
    name: str = "image"
    model: str = "klein-q4"
    prompt: str = ""
    size: int = 512
    seed: int = 42
    count: int = 1
    steps: int | None = None
    cfg: float | None = None
    profile: str = "balanced"
    vram_gib: float = 5.0
    ram_gib: float = 0
    low_ram: bool = False
    cache: bool = True
    sequential: bool = False
    chunk_size: int = 0
    auto_split: bool = False
    expect_cache: str | None = None
    reference_size: int | None = None
    measure: bool = False
    tile_vae: bool = True
    threads: int | None = None
    reference: Path | None = None
    mask: Path | None = None
    output: Path = Path("output")

    def __post_init__(self):
        if not isinstance(self.model, str) or self.model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}")
        if (
            not isinstance(self.name, str)
            or len(self.name) > 120
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.name)
        ):
            raise ValueError("name must start with a letter or digit and use letters, digits, . _ or -")
        if (
            not isinstance(self.prompt, str)
            or not self.prompt.strip()
            or "\0" in self.prompt
            or len(self.prompt) > 16000
        ):
            raise ValueError("provide a non-empty prompt up to 16000 characters")
        if not isinstance(self.profile, str) or self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if self.mask and not self.reference:
            raise ValueError("mask requires a reference image")
        if type(self.chunk_size) is not int or not 0 <= self.chunk_size <= MAX_BATCH:
            raise ValueError(f"chunk_size must be a whole number from 0 to {MAX_BATCH}")
        if self.expect_cache not in (None, "warm", "cold", "off"):
            raise ValueError("expect_cache must be cold, warm or off")
        for key in ("auto_split", "tile_vae", "measure", "cache", "sequential", "low_ram"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be true or false")
        for key in ("size", "count", "seed", "steps", "threads"):
            value = getattr(self, key)
            if value is None and key in ("steps", "threads"):
                continue
            if type(value) is not int or value < (0 if key == "seed" else 1):
                raise ValueError(f"invalid integer for {key}")
        if (
            self.size > 4096
            or self.count > MAX_BATCH
            or (self.steps or 0) > 250
            or (self.threads or 0) > 512
        ):
            raise ValueError(f"Maximum size 4096, count {MAX_BATCH}, steps 250 and threads 512")
        if self.size * self.size * self.count > 64 * 1024**2:
            raise ValueError("Batch exceeds 64 megapixels. Reduce size or count.")
        if self.reference_size is not None and (
            type(self.reference_size) is not int or not 0 <= self.reference_size <= 8192
        ):
            raise ValueError("reference_size must be 0 (original) or an integer up to 8192")
        if self.size % 16:
            raise ValueError("size must be a multiple of 16")
        if self.seed + self.count > 2**63:
            raise ValueError("seed range exceeds signed 64-bit integers")
        for key in ("cfg", "vram_gib", "ram_gib"):
            value = getattr(self, key)
            if value is None and key == "cfg":
                continue
            if (
                type(value) not in (int, float)
                or not 0 <= value <= 4096
                or not isfinite(value)
                or (key == "cfg" and not 0 < value <= 100)
            ):
                raise ValueError(f"{key} is outside the allowed range")

    @property
    def effective_ram_gib(self):
        if self.low_ram:
            return min(self.ram_gib or LOW_RAM_GIB, LOW_RAM_GIB)
        return self.ram_gib

    @property
    def directory(self):
        return self.output / self.model / str(self.size)


# All GPU profiles leave the repeated diffusion steps on the GPU.
# {gpu} is MAQUETTE_DEVICE, cuda0 by default (see backend.device).
PROFILES = {
    "balanced": "diffusion={gpu},te=cpu,vae={gpu}",
    "low": "diffusion={gpu},te=cpu,vae=cpu",
    "staged": "{gpu}",
    "auto": None,
    "cpu": "cpu",
}

PATHS = ("reference", "mask", "output")
KEYS = {f.name for f in fields(Job)}


def _options(data, base):
    if not isinstance(data, dict):
        raise ValueError("each job must be a YAML mapping")
    if extra := data.keys() - KEYS:
        raise ValueError(f"unknown setting(s): {', '.join(map(str, extra))}")
    parsed = dict(data)
    for key in PATHS:
        if key not in parsed or (key != "output" and parsed[key] is None):
            continue
        path = parsed[key]
        if not isinstance(path, str) or not path.strip() or "\0" in path:
            raise ValueError(f"{key} must be a non-empty path")
        parsed[key] = (base / Path(path).expanduser()).resolve()
    return parsed


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node)
            if not isinstance(key, str) or key in seen:
                raise ValueError(f"Invalid or duplicate key {key!r} on line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep)


@dataclass(frozen=True)
class Workflow:
    jobs: list[Job]
    report: Path | None = None
    continue_on_error: bool = False
    isolate_jobs: bool = False
    action: str = "run"
    cpu: bool = False
    benchmark: bool = False


def report_path(value, base: Path) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("report must be a JSON Lines file path")
    path = (base / Path(value).expanduser()).resolve()
    if path.suffix.lower() != ".jsonl" or path.is_dir():
        raise ValueError("report must point to a .jsonl file")
    return path


def load_workflow(config: Path | None, overrides: dict, *, base_dir=None) -> Workflow:
    base = Path.cwd()
    data = {}
    if config:
        base = base_dir or config.resolve().parent
        data = yaml.load(config.read_text(encoding="utf-8"), Loader=UniqueLoader)
        if not isinstance(data, dict):
            raise ValueError("the YAML root must be a mapping")
    action = data.pop("action", "run")
    report = report_path(data.pop("report", None), base)
    if action == "probe":
        cpu = data.pop("cpu", False)
        if data or overrides or type(cpu) is not bool:
            raise ValueError("A probe accepts only action, report and a boolean cpu setting")
        return Workflow([], report, action="probe", cpu=cpu)
    if action != "run":
        raise ValueError("action must be run or probe")
    benchmark = data.pop("benchmark", False)
    if type(benchmark) is not bool:
        raise ValueError("benchmark must be true or false")
    keep = data.pop("continue_on_error", False)
    isolate = data.pop("isolate_jobs", False)
    if type(keep) is not bool or type(isolate) is not bool:
        raise ValueError("continue_on_error and isolate_jobs must be true or false")
    entries = data.pop("jobs", [{}])
    if not isinstance(entries, list) or not entries:
        raise ValueError("jobs must be a non-empty list")
    defaults = _options(data, base)
    cli = _options(overrides, Path.cwd())
    jobs = []
    for index, entry in enumerate(entries, start=1):
        try:
            job = Job(**(defaults | _options(entry, base) | cli))
        except ValueError as exc:
            raise ValueError(f"job {index}: {exc}") from exc
        jobs.append(job)
    return Workflow(jobs, report, keep, isolate, benchmark=benchmark)


def load_jobs(config: Path | None, overrides: dict) -> list[Job]:
    return load_workflow(config, overrides).jobs
