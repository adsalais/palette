"""Isolate model loads and save PNG candidates for human review."""

from collections import defaultdict
from contextlib import contextmanager, closing
from dataclasses import asdict, replace
import secrets
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw

from .backend import command
from .models import MODELS
from .engine import Engine, OutOfMemory
from .images import opened, staged, publish, digest, read_record, save_record
from .workflow import Job
from .report import trial


@contextmanager
def gpu_usage(enabled: bool, measurements=None):
    """Keep the sampling process separate from the timed generation."""
    if measurements is None:
        measurements = {}
    if not enabled:
        yield measurements
        return
    with tempfile.TemporaryFile() as log:
        prefix = ["stdbuf", "-oL"] if shutil.which("stdbuf") else []
        try:
            monitor = subprocess.Popen(
                [
                    *prefix,
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "--loop-ms=250",
                ],
                stdout=log,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            print("Cannot start nvidia-smi, skipping VRAM sampling.")
            yield measurements
            return
        try:
            yield measurements
        finally:
            monitor.terminate()
            try:
                monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
            log.seek(0)
            samples = [int(line) for line in log if line.strip().isdigit()]
            if samples:
                measurements["gpu0_peak_mib"] = max(samples)
                print(f"  GPU 0 sampled peak including other processes: {max(samples)} MiB")
            else:
                print("No GPU memory samples available.")


def prepare(job, destination, source_hash, mask_hash):
    """Only keep original pixels during inference for a masked composite."""
    expected = (job.size, job.size)
    edge = job.size if job.reference_size is None else job.reference_size
    with opened(
        job.reference, edge=None if job.mask else edge, decode=True, expected_hash=source_hash
    ) as image:
        if job.mask and image.size != expected:
            raise ValueError(f"masked edits require a {job.size}x{job.size} reference and mask")
        if image.mode == "RGB" and "transparency" not in image.info and not job.mask:
            image.info.clear()
            image.save(destination)
            return
        rgba = image.convert("RGBA")
        with Image.new("RGB", rgba.size, "white") as canvas:
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            canvas.save(destination)
    if job.mask:
        with opened(job.mask, decode=True, expected_hash=mask_hash) as image:
            if (
                image.size != expected
                or image.mode not in ("1", "L", "RGB")
                or "transparency" in image.info
            ):
                raise ValueError("Use an opaque mask matching the output size.")
            mask = image.convert("L")
            if not mask.getbbox():
                raise ValueError("The mask is entirely black. Paint the edit region white.")
            return rgba, mask


def sheet(root: Path, entries: list[tuple[str, Path]]) -> None:
    # Limit sheet memory even when a workflow has many jobs.
    for start in range(0, len(entries), 12):
        page = entries[start : start + 12]
        cols = min(3, len(page))
        rows = (len(page) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * 340, rows * 386), "#ecedf0")
        draw = ImageDraw.Draw(canvas)
        for i, (label, path) in enumerate(page):
            x, y = (i % cols) * 340, (i // cols) * 386
            with opened(path, edge=320) as file:
                thumb = file.convert("RGBA")
                canvas.paste(thumb, (x + (340 - thumb.width) // 2, y + (340 - thumb.height) // 2), thumb)
            draw.text((x + 10, y + 340), label, fill="#192d48", font_size=14)
            draw.text((x + 10, y + 362), path.name[:42], fill="#30373d", font_size=13)
        with staged(root) as temp:
            canvas.save(temp, format="PNG")
            output = publish(temp, "review")
        print(f"Review sheet: {output}")


class PreparedReference:
    """Reuse the last small, normalized PNG. Never retain full-size source pixels."""

    def __init__(self):
        self.key = self.png = None

    def prepare(self, job, destination, source_hash, mask_hash):
        edge = job.reference_size if job.reference_size is not None else job.size
        key = (source_hash, job.reference.suffix.lower(), edge)
        if not job.mask and self.key == key:
            destination.write_bytes(self.png)
            return
        result = prepare(job, destination, source_hash, mask_hash)
        if not job.mask and destination.stat().st_size <= 4 * 1024**2:
            self.png = destination.read_bytes()
            self.key = key
        return result


def chunk_limit(job):
    return 1 if job.sequential else min(job.chunk_size or job.count, job.count)


def passes(job, destination):
    limit = chunk_limit(job)
    for start in range(0, job.count, limit):
        yield replace(job, seed=job.seed + start, count=min(limit, job.count - start)), destination


def run_job(
    job: Job,
    binary: str,
    weights: Path,
    *,
    execute=None,
    web_info=None,
    before_save=None,
    reference_hash=None,
    prepared=None,
    metrics=None,
    progress=None,
    resume=None,
) -> list[tuple[str, Path]]:
    if metrics is None:
        metrics = {}
    if execute is None:
        with closing(Engine(binary, weights)) as engine:
            return run_job(
                job,
                binary,
                weights,
                execute=lambda args: engine.execute(args, job, measurements=metrics),
                web_info=web_info,
                before_save=before_save,
                reference_hash=reference_hash,
                prepared=prepared,
                metrics=metrics,
                progress=progress,
                resume=resume,
            )
    model = MODELS[job.model]
    for component in model.files:
        if not component.present(weights):
            raise RuntimeError(
                f"Missing {component.filename}. Run maquette image fetch --model {job.model} or use --download."
            )
    records = []
    batch, offset = resume or (secrets.token_hex(12), 0)
    if not 0 <= offset < job.count:
        raise ValueError("This batch has no remaining images.")
    metrics.update(completed=offset, chunks=[], retries=0)
    limit = chunk_limit(job)
    elapsed = 0.0
    published = []
    with tempfile.TemporaryDirectory(prefix="refgen-") as temp:
        reference = composite = mask_hash = None
        if job.reference:
            reference_hash = reference_hash or digest(job.reference)
            mask_hash = digest(job.mask) if job.mask else None
            reference = Path(temp, "reference.png")
            prepare_image = prepared.prepare if prepared else prepare
            composite = prepare_image(job, reference, reference_hash, mask_hash)
            records.append(("Original", job.reference))
        job.directory.mkdir(parents=True, exist_ok=True)
        metadata = asdict(job) | {
            "kind": "edit" if reference else "create",
            "effective_ram_gib": job.effective_ram_gib,
            "reference_hash": reference_hash,
            "mask_hash": mask_hash,
            "batch": batch,
            "steps": job.steps or model.steps,
            "cfg": job.cfg or model.cfg,
            "backend": binary,
            "weights": [f.filename for f in model.files],
            "cache_enabled": job.cache,
        }
        if web_info is not None:
            metadata["web"] = web_info
        with gpu_usage(job.measure and job.profile != "cpu", metrics):
            while offset < job.count:
                n = min(limit, job.count - offset)
                step = replace(job, seed=job.seed + offset, count=n)
                if progress:
                    progress(offset, n)
                # Isolate each attempt so no incomplete PNG can leak into a smaller retry.
                with tempfile.TemporaryDirectory(dir=temp) as work:
                    target = Path(work, "candidate.png")
                    args = command(step, binary, weights, target, reference)
                    start = time.perf_counter()
                    try:
                        stats = execute(args) or {}
                    except OutOfMemory:
                        if not job.auto_split or n == 1:
                            raise
                        limit = (n + 1) // 2
                        metrics["retries"] += 1
                        print(f"Out of memory at {n} images. Retrying with {limit}.", flush=True)
                        continue
                    finally:
                        elapsed += time.perf_counter() - start
                        metrics["seconds_for_batch"] = round(elapsed, 3)
                    if "engine_peak_mib" in stats:
                        metrics["engine_peak_mib"] = max(
                            stats["engine_peak_mib"], metrics.get("engine_peak_mib", 0)
                        )
                    metrics.setdefault("cache", stats.get("cache", "off"))
                    candidates = (
                        [target] if n == 1 else [target.with_name(f"candidate_{i}.png") for i in range(n)]
                    )
                    for path in candidates:
                        if not path.is_file():
                            raise RuntimeError(f"sd-cli returned without producing {path.name}")
                        with opened(path, decode=True) as image:
                            if image.size != (job.size, job.size):
                                raise RuntimeError(f"Unexpected image size {image.size} from sd-cli")
                    if before_save:
                        before_save()
                    metrics["chunks"].append(n)
                    for index, path in enumerate(candidates):
                        stem = f"{job.name}-s{job.seed}" + (f"-{offset + 1:02d}" if job.count > 1 else "")
                        info = metadata | {
                            "batch_index": offset,
                            "call_seed": step.seed,
                            "call_count": n,
                            "call_index": index,
                            "cache": metrics["cache"],
                        }
                        # Each PNG and its sidecar survive an error in a later call.
                        with staged(job.directory) as tmp:
                            if composite:
                                with opened(path, decode=True) as image:
                                    Image.composite(image.convert("RGBA"), *composite).save(
                                        tmp, format="PNG"
                                    )
                            else:
                                shutil.copyfile(path, tmp)
                            info["image_hash"] = digest(tmp)
                            dest = publish(tmp, stem, info)
                        published.append((dest, info))
                        offset += 1
                        metrics["completed"] = offset
                        print(f"  {dest}", flush=True)
                    if progress:
                        progress(offset, 0)
        for dest, info in published:
            save_record(dest.with_suffix(".json"), info | metrics)
            label = f"{job.model}  {job.size}px  {job.profile}  {elapsed:.1f}s"
            if "gpu0_peak_mib" in metrics:
                label += f"  {metrics['gpu0_peak_mib']} MiB"
            records.append((label, dest))
    print(f"  {elapsed:.2f}s for {len(published)} image(s), cache {metrics['cache']}", flush=True)
    return records


def _run_trial(job, binary, weights, engine, prepared, report, benchmark, run_id):
    settings = asdict(job)
    settings.pop("prompt")
    settings["cache_enabled"] = settings.pop("cache")
    settings["effective_ram_gib"] = job.effective_ram_gib
    settings["steps"] = job.steps or MODELS[job.model].steps
    settings["cfg"] = job.cfg or MODELS[job.model].cfg
    metrics = {}
    with trial(
        report, run_id=run_id, benchmark=benchmark, action="edit" if job.reference else "run", **settings
    ) as row:
        try:
            records = run_job(
                job,
                binary,
                weights,
                execute=lambda args: engine.execute(args, job, measurements=metrics),
                prepared=prepared,
                metrics=metrics,
            )
        finally:
            # Even a failed engine call can provide useful VRAM and host samples.
            row.update(metrics)
        row["images"] = [path for _, path in records[-job.count :]]
        row["seconds_per_image"] = round(metrics["seconds_for_batch"] / job.count, 3)
        missing = []
        if benchmark:
            if job.profile != "cpu" and "gpu0_peak_mib" not in metrics:
                missing.append("No GPU 0 memory samples")
            if job.cache and metrics["cache"] == "off" and job.expect_cache is None:
                missing.append("The requested model cache is unavailable")
            if not metrics.get("engine_peak_mib"):
                missing.append("No engine RAM reading")
        if job.expect_cache is not None and metrics["cache"] != job.expect_cache:
            missing.append(f"Expected cache {job.expect_cache}, observed {metrics['cache']}")
        if missing:
            row.update(status="inconclusive", reason=". ".join(missing))
            print("Inconclusive — " + row["reason"])
        if report:
            print(
                f"  Per image {row['seconds_per_image']} s | GPU 0 peak {row.get('gpu0_peak_mib', 'n/a')} MiB"
                f" | engine peak {row.get('engine_peak_mib', 'n/a')} MiB"
            )
        return records, bool(missing)


def run(
    jobs: list[Job],
    binary: str,
    weights: Path,
    *,
    dry_run=False,
    keep_going=False,
    isolate_jobs=False,
    report=None,
    benchmark=False,
) -> int:
    if report:
        print(f"Report: {report}")
    with closing(Engine(binary, weights)) as engine:
        return _run(jobs, binary, weights, dry_run, keep_going, engine, isolate_jobs, report, benchmark)


def _run(
    jobs, binary, weights, dry_run, keep_going, engine, isolate_jobs, report, benchmark
):
    run_id = secrets.token_hex(8)
    incomplete = False
    prepared = PreparedReference()
    reviews = defaultdict(list)
    failures = 0
    if not dry_run and not engine.supported and any(j.cache for j in jobs):
        print("Persistent worker unavailable. Each invocation loads weights. Run maquette image setup for caching.")
    for index, job in enumerate(jobs, 1):
        engine.check()
        print(f"[{index}/{len(jobs)}] {job.name} / {job.model} / {job.size} / {job.profile}", flush=True)
        if dry_run:
            for step, destination in passes(job, Path("candidate.png")):
                print(shlex.join(command(step, binary, weights, destination, job.reference)))
            print(f"  -> {job.directory} (mask: {job.mask}, cache: {job.cache}, isolate: {isolate_jobs})")
            continue
        try:
            # Exclude teardown of a previous worker from the next baseline.
            if isolate_jobs or not job.cache:
                engine.close()
            records, missing = _run_trial(job, binary, weights, engine, prepared, report, benchmark, run_id)
            incomplete |= missing
            reviews[job.output].extend(records)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            engine.close()
            failures += 1
            print(f"Failed {job.name} ({job.model}): {exc}", flush=True)
            if not keep_going:
                break
    engine.close()
    engine.check()
    for root, entries in reviews.items():
        if len(entries) > 1:
            # Show a shared original once when comparing several edits of it.
            sheet(root, list(dict.fromkeys(entries)))
    engine.check()
    return 1 if failures else 2 if incomplete else 0


def smoke(binary, weights, output, model, profile):
    """Use actual output paths, including version suffixes from previous runs."""
    base = Job(
        name="cold",
        model=model,
        profile=profile,
        output=output.resolve(),
        measure=True,
        prompt="One chestnut cow with two short cream horns. Full body in view on a plain white background.",
    )
    with closing(Engine(binary, weights)) as engine:
        if not engine.supported:
            raise RuntimeError("Run maquette image setup and select its sd-cli for the model cache smoke test.")
        original = None
        records = []
        for name in ("cold", "warm", "edit"):
            job = replace(base, name=name)
            if name == "edit":
                job = replace(
                    job,
                    reference=original,
                    prompt="Lengthen both horns. Keep the cow, pose and background unchanged.",
                )
            label, path = run_job(job, binary, weights, execute=lambda args: engine.execute(args, job))[-1]
            record = read_record(path.with_suffix(".json"))
            if record["cache"] != ("cold" if name == "cold" else "warm"):
                raise RuntimeError("Expected reuse of the same model context.")
            if name == "cold":
                original = path
            records.append((name + " " + label, path))
            print(
                f"{name}: {record['seconds_for_batch']} s, engine peak {record.get('engine_peak_mib', 'unavailable')} MiB"
            )
    sheet(base.output, records)
