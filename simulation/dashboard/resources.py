"""Resource monitoring for the top bar: CPU/RAM via psutil (always available), GPU via `nvidia-smi`
(best-effort -- absent on a machine with no NVIDIA GPU, which must not break the rest of the bar)."""

from __future__ import annotations

import shutil
import subprocess

import psutil


def read_cpu_ram() -> tuple[float, float]:
    """(cpu_percent, ram_percent). cpu_percent is non-blocking (compares against the last call)."""
    return psutil.cpu_percent(interval=None), psutil.virtual_memory().percent


def read_gpu() -> tuple[float, float, float] | None:
    """(utilization_pct, used_mb, total_mb), or None if nvidia-smi isn't available/fails."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
        if out.returncode != 0:
            return None
        util, used, total = (float(x.strip()) for x in out.stdout.strip().splitlines()[0].split(","))
        return util, used, total
    except Exception:
        return None
