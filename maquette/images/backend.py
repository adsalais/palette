"""Build and invoke stable-diffusion.cpp without a server or a PyTorch installation."""

from contextlib import contextmanager
import csv
import os
import re
from pathlib import Path
import shutil
import subprocess

from .models import MODELS
from .engine import mark_worker, supports_cache
from .workflow import Job, PROFILES
from .report import trial

TAG = "master-1248-c48ce01"
SOURCE = "https://github.com/leejet/stable-diffusion.cpp.git"
BUILD_ROOT = Path(".vendor") / f"sd-{TAG}"


def executable(explicit: str | None) -> str:
    if explicit or os.getenv("MAQUETTE_SD_CLI"):
        return os.path.expanduser(explicit or os.environ["MAQUETTE_SD_CLI"])
    local = BUILD_ROOT / "build/bin/sd-cli"
    return str(local.resolve()) if local.is_file() else "sd-cli"


def installed_devices(binary) -> list[tuple[str, str]]:
    """Vulkan devices as (index, name) in the order the engine sees them."""
    try:
        result = subprocess.run(
            [str(binary), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return re.findall(r"^vulkan(\d+)\s+(.+)$", result.stdout, re.IGNORECASE | re.MULTILINE)


def device() -> str:
    """GPU used by the GPU profiles, as sd-cli --list-devices names it: cuda0, vulkan0..."""
    name = os.getenv("MAQUETTE_DEVICE", "").strip() or "cuda0"
    if not re.fullmatch(r"[a-z]+[0-9]+", name, re.IGNORECASE):
        raise ValueError(f"MAQUETTE_DEVICE must be a device name such as cuda0 or vulkan0, not {name!r}")
    return name.lower()


def worker_source(original):
    """Adapt only the pinned CLI entry point. Fail closed if its contract changes."""
    replacements = {
        "int main(int argc, const char* argv[]) {": "int refgen_run(int argc, const char* argv[], bool keep_context) {",
        "ctx_params.run_once = true;": "ctx_params.run_once = !keep_context;",
        "SDCtxPtr sd_ctx(create_sd_context(sd_ctx_params));": "static SDCtxPtr sd_ctx(create_sd_context(sd_ctx_params));",
        "generate_sd_image(sd_ctx.get(), gen_params.to_image_opt(), &generated);": "generate_sd_image(sd_ctx.get(), gen_params.to_image_opt(), &generated);\n"
        "            sd_set_prompt_image_callback(sd_ctx.get(), nullptr, nullptr);",
    }
    for old, new in replacements.items():
        if original.count(old) != 1:
            raise RuntimeError(f"Unsupported sd-cli source. Expected {TAG}.")
        original = original.replace(old, new)
    return original + "\n" + Path(__file__).with_name("worker.cpp").read_text()


@contextmanager
def worker_build():
    # Keep upstream's target, compile options and CUDA linking intact.
    main = BUILD_ROOT / "examples/cli/main.cpp"
    original = main.read_bytes()
    if original != subprocess.check_output(["git", "-C", BUILD_ROOT, "show", "HEAD:examples/cli/main.cpp"]):
        raise RuntimeError(f"Local changes to {main}. Build from a clean checkout.")
    try:
        main.write_text(worker_source(original.decode()))
        yield
    finally:
        main.write_bytes(original)


def setup(cpu: bool, parallel: int) -> None:
    if parallel < 1:
        raise ValueError("--parallel must be positive")
    required = ["git", "cmake"] + ([] if cpu else ["nvcc"])
    if missing := [name for name in required if not shutil.which(name)]:
        raise RuntimeError(
            f"Missing build tools: {', '.join(missing)}. See README.md for prebuilt options."
        )
    if not BUILD_ROOT.exists():
        subprocess.run(["git", "clone", "--branch", TAG, "--depth", "1", SOURCE, BUILD_ROOT], check=True)
    revision = subprocess.check_output(["git", "-C", BUILD_ROOT, "rev-parse", "HEAD"], text=True).strip()
    if not revision.startswith(TAG.split("-")[-1]):
        raise RuntimeError(f"Unexpected revision {revision} in {BUILD_ROOT}, expected {TAG}")
    subprocess.run(["git", "-C", BUILD_ROOT, "submodule", "update", "--init", "--recursive"], check=True)
    build = BUILD_ROOT / "build"
    cmake = [
        "cmake",
        "-S",
        BUILD_ROOT,
        "-B",
        build,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSD_BUILD_EXAMPLES=ON",
        f"-DSD_CUDA={'OFF' if cpu else 'ON'}",
    ]
    subprocess.run(cmake, check=True)
    with worker_build():
        subprocess.run(
            [
                "cmake",
                "--build",
                build,
                "--config",
                "Release",
                "--target",
                "sd-cli",
                "--parallel",
                str(parallel),
            ],
            check=True,
        )
    mark_worker(build / "bin/sd-cli")
    print(f"Built {build / 'bin/sd-cli'}")


def probe(binary: str, cpu: bool, *, report=None, dry_run=False) -> None:
    if report:
        print(f"Report: {report}")
    if dry_run:
        print(f"Probe system RAM, {'CPU' if cpu else 'NVIDIA GPU 0'} and {binary} without loading weights.")
        return
    with trial(report, action="probe", cpu=cpu, binary=binary) as row:
        _probe(binary, cpu, row)


def _probe(binary, cpu, row):
    row["cpu_threads"] = os.cpu_count()
    print(f"CPU threads visible: {row['cpu_threads']}")
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key = "ram_total_mib" if line.startswith("MemTotal:") else "ram_available_mib"
                row[key] = int(line.split()[1]) // 1024
                print(f"{line.split(':')[0]}: {row[key] / 1024:.1f} GiB")
    if not cpu:
        if not shutil.which("nvidia-smi"):
            raise RuntimeError("nvidia-smi missing. Check the NVIDIA driver.")
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
        if result.returncode:
            raise RuntimeError("NVIDIA probe failed. " + (result.stderr or result.stdout).strip())
        try:
            name, driver, total, free = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
            row.update(gpu0=name, driver=driver, gpu0_total_mib=int(total), gpu0_free_mib=int(free))
        except (StopIteration, ValueError, csv.Error) as exc:
            raise RuntimeError(f"Unexpected nvidia-smi output: {result.stdout.strip()}") from exc
        print(f"GPU 0: {name}, driver {driver}, {free} of {total} MiB free")
    if not (path := shutil.which(binary)):
        raise RuntimeError(f"{binary} missing. Run maquette image setup or specify --sd-cli PATH.")
    print(f"Checking {path}")
    help_text = subprocess.run(
        [path, "--help"], capture_output=True, text=True, errors="replace", timeout=10
    )
    required = [
        "--backend",
        "--params-backend",
        "--max-vram",
        "--max-ram",
        "--vae",
        "--width",
        "--height",
        "--steps",
        "--cfg-scale",
        "--sampling-method",
        "--seed",
        "--prompt",
        "--output",
        "--output-begin-idx",
        "--mmap",
        "--threads",
        "--llm",
        "--diffusion-model",
        "--vae-tiling",
        "--batch-count",
        "--ref-image",
    ]
    flags = set(re.findall(r"--[a-z0-9-]+", help_text.stdout + help_text.stderr))
    if missing := [flag for flag in required if flag not in flags]:
        row["missing_flags"] = missing
        raise RuntimeError(f"Check your sd-cli build ({TAG}). Missing options: {', '.join(missing)}")
    row["cache_available"] = supports_cache(binary)
    print("Persistent worker:", "available" if row["cache_available"] else "unavailable, run maquette image setup")
    if not cpu and "--list-devices" in flags:
        gpu = row["device"] = device()
        devices = subprocess.run(
            [path, "--list-devices"], capture_output=True, text=True, errors="replace", timeout=10
        )
        row["devices"] = devices.stdout.strip()
        print(row["devices"])
        kind, index = re.fullmatch(r"([a-z]+)([0-9]+)", gpu).groups()
        if devices.returncode or not re.search(rf"\b{kind}[ :]*{index}\b", row["devices"], re.IGNORECASE):
            raise RuntimeError(
                f"sd-cli could not list device {gpu}. Set MAQUETTE_DEVICE to a name listed above "
                "and check the engine build and driver. " + devices.stderr.strip()
            )
        print(f"GPU profiles use {gpu}.")
    print("CLI options present. A real generation is required to check backend support and memory.")


def command(job: Job, binary: str, root: Path, destination: Path, reference: Path | None) -> list[str]:
    model = MODELS[job.model]
    args = [
        binary,
        "--diffusion-model",
        str(root / model.diffusion.filename),
        "--llm",
        str(root / model.encoder.filename),
        "--vae",
        str(root / model.vae.filename),
        "--width",
        str(job.size),
        "--height",
        str(job.size),
        "--steps",
        str(job.steps or model.steps),
        "--cfg-scale",
        str(job.cfg or model.cfg),
        "--sampling-method",
        "euler",
        "--seed",
        str(job.seed),
        "--batch-count",
        str(job.count),
        "--prompt",
        job.prompt.strip(),
        "--output",
        str(destination),
        "--output-begin-idx",
        "0",
    ]
    if backend := PROFILES[job.profile]:
        args += ["--backend", backend.format(gpu=device())]
    if job.profile != "cpu":
        args += ["--max-vram", str(job.vram_gib)]
    if job.effective_ram_gib:
        args += ["--max-ram", str(job.effective_ram_gib)]
    if job.profile == "staged":
        # Host residency for one-time components. Compute remains on the GPU.
        args += ["--params-backend", "te=cpu,vae=cpu"]
    else:
        args += ["--mmap"]
    if job.tile_vae:
        args += ["--vae-tiling"]
    if job.threads:
        args += ["--threads", str(job.threads)]
    if reference:
        args += ["--ref-image", str(reference)]
    return args
