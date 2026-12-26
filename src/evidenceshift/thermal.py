"""Optional NVIDIA GPU thermal guard for fan-limited workstations (e.g., fan.speed=0%)."""

from __future__ import annotations

import subprocess
import time
from typing import Optional


def read_gpu_temp_c() -> Optional[int]:
    """Return current GPU temperature in Celsius, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        first = out.splitlines()[0].strip()
        return int(float(first))
    except Exception:
        return None


def wait_for_thermal_headroom(
    max_temp_c: int,
    cool_temp_c: int,
    poll_seconds: int = 10,
    max_wait_seconds: int = 240,
) -> None:
    """Pause execution if GPU temperature hits ``max_temp_c`` until it drops to ``cool_temp_c``."""
    if max_temp_c <= 0:
        return
    temp = read_gpu_temp_c()
    if temp is None or temp < max_temp_c:
        return
    print(
        f"[THERMAL] temp={temp}C >= {max_temp_c}C — pausing until <= {cool_temp_c}C",
        flush=True,
    )
    waited = 0
    while waited < max_wait_seconds:
        time.sleep(poll_seconds)
        waited += poll_seconds
        temp = read_gpu_temp_c()
        if temp is None or temp <= cool_temp_c:
            print(f"[THERMAL] resumed at temp={temp}C after {waited}s cooldown", flush=True)
            return
    print(
        f"[THERMAL] max_wait={max_wait_seconds}s reached (temp={temp}C); resuming cautiously",
        flush=True,
    )
