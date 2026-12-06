from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class VramSnapshot:
    used_mib: int
    total_mib: int


def query_nvidia_smi_vram(timeout_s: float = 2.0) -> VramSnapshot:
    """Query GPU VRAM used/total in MiB via nvidia-smi; returns (0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=timeout_s,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return VramSnapshot(0, 0)
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 2:
            return VramSnapshot(used_mib=int(float(parts[0])), total_mib=int(float(parts[1])))
    except Exception:
        pass
    return VramSnapshot(0, 0)


VramProbeFn = Callable[[], VramSnapshot]
