"""Per-stage measurements that also work without PyTorch for CPU-only workflows."""

import gc
import json
import sys
import time
from contextlib import contextmanager, suppress
from datetime import datetime, timezone


def cuda():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return torch.cuda
    return None


def recover():
    gc.collect()
    if gpu := cuda():
        with suppress(RuntimeError):
            gpu.empty_cache()


@contextmanager
def measure(args, stage, *, gpu=True, **details):
    """Report one stage. CPU writers must never reset CUDA peak counters."""
    path = getattr(args, "report", None)
    row = {
        key: getattr(args, key)
        for key in (
            "compression",
            "offset_bits",
            "reconstruction",
            "rgb565",
            "model",
            "quant",
            "device",
            "cpu_conditioner",
            "steps",
            "seed",
            "chunk",
            "seed_grid",
            "fused",
            "size",
            "max_faces",
            "output",
        )
        if hasattr(args, key)
    }
    row.update(stage=stage, status="ok", time=datetime.now(timezone.utc).isoformat())
    row.update(details)
    if gpu and (device := cuda()):
        device.synchronize()
        device.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        yield row
        if gpu and (device := cuda()):
            device.synchronize()
    except Exception as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        row["seconds"] = round(time.monotonic() - start, 4)
        with suppress(ImportError):
            import resource

            # Linux reports KiB. This high-water mark covers the entire worker.
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row["process_peak_mib"] = round(rss / (2**20 if sys.platform == "darwin" else 1024), 1)
        if gpu and (device := cuda()):
            with suppress(RuntimeError):
                row.update(
                    peak_allocated_mib=round(device.max_memory_allocated() / 2**20, 1),
                    peak_reserved_mib=round(device.max_memory_reserved() / 2**20, 1),
                    gpu=device.get_device_name(),
                    torch=sys.modules["torch"].__version__,
                )
                free, total = device.mem_get_info()
                row.update(free_after_mib=round(free / 2**20), total_mib=round(total / 2**20))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
        if path or "peak_allocated_mib" in row:
            info = " ".join(str(row[k]) for k in ("model", "quant", "resolution") if row.get(k))
            peak = (
                f"  {row['peak_allocated_mib']} MiB allocated, {row['peak_reserved_mib']} MiB reserved"
                if "peak_allocated_mib" in row
                else ""
            )
            print(f"{stage} {info}  {row['status']}  {row['seconds']:.2f}s{peak}", flush=True)
