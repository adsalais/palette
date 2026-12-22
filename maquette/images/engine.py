"""One serial, cancellable engine per studio or workflow. No listening socket."""

from concurrent.futures import CancelledError
from contextlib import suppress
import os
from pathlib import Path
import re
import select
import sys
import shutil
import subprocess
import threading

from .models import MODELS


def identity(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def mark_worker(binary):
    binary.with_name(binary.name + ".refgen-v1").write_text(str(identity(binary)))


def supports_cache(binary):
    try:
        path = Path(shutil.which(binary) or binary).resolve()
        return os.name == "posix" and path.with_name(path.name + ".refgen-v1").read_text() == str(
            identity(path)
        )
    except (OSError, ValueError):
        return False


def stop(process):
    if process.stdin:
        with suppress(BrokenPipeError):
            process.stdin.close()
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class OutOfMemory(RuntimeError):
    """Only explicit allocation failures are eligible for a smaller retry."""


OOM = re.compile(
    rb"out of memory|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED|std::bad_alloc|CUDA_ERROR_OUT_OF_MEMORY"
    rb"|ErrorOutOfDeviceMemory|Device memory allocation of size",
    re.I,
)


def capture_output(proc):
    # Drain continuously so verbose CUDA builds never block on a full pipe.
    # Keep only a small tail, never include the engine's full log in HTTP responses.
    proc.diagnostics = b""

    def drain():
        with proc.stdout:
            while chunk := proc.stdout.read1(8192):
                proc.diagnostics = (proc.diagnostics + chunk)[-32768:]
                try:
                    sys.stderr.write(chunk.decode(errors="replace"))
                    sys.stderr.flush()
                except (OSError, ValueError):
                    pass

    proc.drain = threading.Thread(target=drain, daemon=True)
    proc.drain.start()


def available_ram(measurements):
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) // 1024
                measurements["min_ram_available_mib"] = min(
                    measurements.get("min_ram_available_mib", available), available
                )
                break
    except OSError:
        pass


def sample_peak(proc, measurements):
    try:
        for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                update_peak(measurements, int(line.split()[1]))
                break
    except OSError:
        pass


def update_peak(measurements, kib):
    if kib:
        measurements["engine_peak_mib"] = max(round(kib / 1024, 1), measurements.get("engine_peak_mib", 0))


class Engine:
    """The owner serializes calls. Only status and cancellation cross threads."""

    def __init__(self, binary, weights, cancelled=None):
        self.binary, self.weights = binary, weights
        self.cancelled = cancelled or threading.Event()
        self.process = self.reader = self.key = None
        self.supported = supports_cache(binary)
        self.description = None

    def close(self):
        self.description = None
        if self.reader is not None:
            os.close(self.reader)
            self.reader = None
        if self.process is not None:
            stop(self.process)
            self.process = self.key = None

    def status(self):
        proc = self.process
        live = proc and proc.poll() is None
        return {"available": self.supported, "loaded": self.description if live else None}

    def check(self):
        if self.cancelled.is_set():
            raise CancelledError()

    def _start(self, job, capture):
        self.reader, writer = os.pipe()
        try:
            self.process = subprocess.Popen(
                [self.binary, "--refgen-worker-v1", str(writer)],
                stdin=subprocess.PIPE,
                pass_fds=(writer,),
                **capture,
            )
        finally:
            os.close(writer)
        if capture:
            capture_output(self.process)
        self.description = {"model": job.model, "profile": job.profile, "ready": False}

    def _wait(self, proc, measurements, measure, worker):
        while True:
            self.check()
            if measure:
                available_ram(measurements)
            if measure and worker:
                sample_peak(proc, measurements)
            if worker:
                if select.select([self.reader], [], [], 0.1)[0]:
                    if os.read(self.reader, 1) == b"1":
                        if measure:
                            sample_peak(proc, measurements)
                            available_ram(measurements)
                        return
                    break
                if proc.poll() is not None:
                    break
            elif measure and hasattr(os, "wait4"):
                # Reap this child directly. Polling /proc misses short-lived peaks.
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if not pid:
                    self.cancelled.wait(0.05)
                    continue
                proc.returncode = os.waitstatus_to_exitcode(status)
                update_peak(measurements, usage.ru_maxrss / (1024 if sys.platform == "darwin" else 1))
                if proc.returncode == 0:
                    return
                break
            else:
                try:
                    if proc.wait(timeout=0.1) == 0:
                        return
                    break
                except subprocess.TimeoutExpired:
                    continue
        self.check()
        if hasattr(proc, "drain"):
            proc.drain.join(timeout=1)
            if OOM.search(proc.diagnostics):
                raise OutOfMemory("Image engine ran out of memory. Reduce the image size or batch.")
        raise RuntimeError(
            f"Image engine stopped (exit {proc.poll()}). Check the terminal. "
            "If memory ran out, try one 512 px image, Low VRAM or disable caching."
        )

    def execute(self, args, job, *, measurements=None):
        self.check()
        if measurements is None:
            measurements = {}
        capture = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT} if job.auto_split else {}
        try:
            if not (job.cache and self.supported):
                measurements.setdefault("cache", "off")
                self.close()
                proc = subprocess.Popen(args, **capture)
                if capture:
                    capture_output(proc)
                try:
                    self._wait(proc, measurements, job.measure, False)
                finally:
                    stop(proc)
            else:
                files = tuple(identity(self.weights / f.filename) for f in MODELS[job.model].files)
                key = (
                    job.model,
                    files,
                    job.profile,
                    job.vram_gib,
                    job.effective_ram_gib,
                    job.threads,
                    job.tile_vae,
                    job.auto_split,
                )
                warm = self.key == key and self.process.poll() is None
                if not warm:
                    self.close()
                    self._start(job, capture)
                    self.key = key
                if capture:
                    self.process.diagnostics = b""
                measurements.setdefault("cache", "warm" if warm else "cold")
                payload = b"\0".join(os.fsencode(v) for v in [str(len(args)), *args]) + b"\0"
                self.process.stdin.write(payload)
                self.process.stdin.flush()
                self._wait(self.process, measurements, job.measure, True)
                self.description = self.description | {"ready": True}
            self.check()
            return measurements
        except BaseException:
            self.close()
            raise
