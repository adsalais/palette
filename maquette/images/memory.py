"""Live GPU and RAM usage for the studio header."""

from pathlib import Path
import subprocess
import threading
import time


class MemoryMonitor:
    """Share one on-demand reading between open tabs, even without NVIDIA tools."""

    def __init__(self):
        self.lock = threading.Lock()
        self.until = 0

    def read(self):
        with self.lock:
            if time.monotonic() < self.until:
                return self.last
            data = {}
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=True,
                )
                used, total = map(int, result.stdout.strip().split(","))
                data.update(gpu_used=used, gpu_total=total)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            try:
                fields = {
                    line.split(":")[0]: int(line.split()[1]) // 1024
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith(("MemTotal:", "MemAvailable:"))
                }
                total = fields["MemTotal"]
                data.update(ram_used=total - fields["MemAvailable"], ram_total=total)
            except (KeyError, OSError, ValueError):
                pass
            self.last, self.until = data, time.monotonic() + 2
            return data
