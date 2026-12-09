from __future__ import annotations

import subprocess
import threading
import time

import psutil

_gpu_cache = {"util": None, "mem_mb": None, "mem_total_mb": None, "temp_c": None, "at": 0.0}
_gpu_started = False


def _gpu_sampler_loop() -> None:
    while True:
        try:
            sample = _gpu_sample()
            if sample is not None:
                _gpu_cache.update(sample)
                _gpu_cache["at"] = time.time()
        except Exception:
            pass
        time.sleep(5.0)


def _gpu_sample() -> dict | None:
    """NVIDIA GPU metrics via nvidia-smi (Linux/Colab/Windows with drivers)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL)
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        if len(parts) >= 4:
            return {"util": float(parts[0]), "mem_mb": float(parts[1]),
                    "mem_total_mb": float(parts[2]), "temp_c": float(parts[3])}
    except Exception:
        pass
    util = _gpu_counter_sample()
    if util is None:
        return None
    return {"util": util, "mem_mb": None, "mem_total_mb": None, "temp_c": None}


def cpu_stats() -> dict:
    try:
        cpu_pct = psutil.cpu_percent(interval=None)
    except Exception:
        cpu_pct = None
    try:
        mem = psutil.virtual_memory()
        ram_pct = mem.percent
        ram_used_gb = mem.used / 2**30
    except Exception:
        ram_pct = ram_used_gb = None
    temp = None
    clock = None
    try:
        temps = psutil.sensors_temperatures()
        vals = [s.current for group in temps.values() for s in group if s.current is not None]
        temp = max(vals) if vals else None
    except Exception:
        pass
    try:
        freq = psutil.cpu_freq()
        clock = freq.current if freq else None
    except Exception:
        pass
    return {"cpu_percent": cpu_pct, "ram_percent": ram_pct, "ram_used_gb": ram_used_gb,
            "cpu_temp_c": temp, "cpu_clock_mhz": clock}


def _gpu_counter_sample() -> float | None:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue)"
             ".CounterSamples | Measure-Object -Property CookedValue -Sum | Select-Object -Expand Sum"],
            text=True, timeout=8, stderr=subprocess.DEVNULL)
        val = float(out.strip())
        return val if val == val else None
    except Exception:
        return None


def gpu_stats() -> dict:
    global _gpu_started
    if not _gpu_started:
        _gpu_started = True
        t = threading.Thread(target=_gpu_sampler_loop, daemon=True)
        t.start()
    return {"gpu_util_percent": _gpu_cache["util"],
            "gpu_mem_mb": _gpu_cache["mem_mb"],
            "gpu_mem_total_mb": _gpu_cache["mem_total_mb"],
            "gpu_temp_c": _gpu_cache["temp_c"]}


def process_memory_mb() -> float:
    try:
        return psutil.Process().memory_info().rss / 1048576
    except Exception:
        return float("nan")


def openvino_devices() -> list[str]:
    try:
        from openvino import Core

        return list(Core().available_devices)
    except Exception:
        return []


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def gpu_name() -> str | None:
    try:
        from openvino import Core

        devs = Core().available_devices
        if "GPU" in devs:
            return Core().get_property("GPU", "FULL_DEVICE_NAME")
    except Exception:
        pass
    return None
