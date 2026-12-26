#!/usr/bin/env python3
"""Benchmark Darkframe's engine on the 24 MP reference NEF.

Usage:
    python tools/bench_pipeline.py [--nef PATH] [--preview-size 1600]

Reports wall-clock timings and Windows peak working-set (fallback: ru_maxrss)
for RAW load, full-resolution develop (disabled / default / heavy recipe) and
preview-size develop.  Numbers are machine-dependent; compare runs on the same
machine with no other heavy processes.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from darkframe.engine import pipeline, rawio  # noqa: E402
from darkframe.model import adjustments as A  # noqa: E402


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_mb() -> float:
    """Peak working set of this process in MiB (Windows); ru_maxrss elsewhere."""
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        ok = k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        if not ok:
            raise OSError("K32GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        import resource  # type: ignore[import-not-found]
        return float(getattr(resource, "getrusage")(getattr(resource, "RUSAGE_SELF")).ru_maxrss) / 1024.0


def heavy_adjustments() -> dict:
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.4
    adj["white_balance"]["mode"] = "auto"
    adj["picture_control"]["name"] = "vivid"
    adj["picture_control"]["clarity"] = 25
    adj["active_dlighting"] = "normal"
    adj["lens"]["auto_distortion"] = "on"
    adj["lens"]["vignette"] = 50
    adj["noise_reduction"].update({"luminance": 30, "color": 30, "method": "better"})
    adj["sharpness"].update({"mode": "unsharp", "amount": 40, "radius": 1.0})
    return adj


def disabled_adjustments() -> dict:
    adj = A.default_adjustments()
    for k in adj["enabled"]:
        adj["enabled"][k] = False
    return adj


def timed(fn):
    gc.collect()
    t0 = time.perf_counter()
    out = fn()
    dt = (time.perf_counter() - t0) * 1000.0
    return dt, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef", default=os.path.join("qa", "sample_images", "DSC_3497.NEF"))
    ap.add_argument("--preview-size", type=int, default=1600)
    args = ap.parse_args()
    if not os.path.exists(args.nef):
        print(f"NEF not found: {args.nef}", file=sys.stderr)
        return 2

    gc.collect()
    base_peak = peak_mb()
    t_load, img = timed(lambda: rawio.load_image(args.nef, max_side=None))
    print(f"RAW load (24 MP, Reconstruct highlight): {t_load:.0f} ms | peak {peak_mb():.0f} MB")
    print(f"  array {img.rgb.shape} {img.rgb.dtype} = {img.rgb.nbytes / 2**20:.0f} MB, base peak {base_peak:.0f} MB")

    for label, adj in (("disabled-all", disabled_adjustments()),
                       ("default", A.default_adjustments()),
                       ("heavy", heavy_adjustments())):
        t, _ = timed(lambda a=adj, im=img: pipeline.develop(im, a))
        print(f"full-res develop {label:13s}: {t:6.0f} ms | peak {peak_mb():.0f} MB")
        gc.collect()

    del img
    gc.collect()
    t_pl, pimg = timed(lambda: rawio.load_image(args.nef, max_side=args.preview_size))
    t_pd, _ = timed(lambda: pipeline.develop(pimg, A.default_adjustments()))
    t_ph, _ = timed(lambda: pipeline.develop(pimg, heavy_adjustments()))
    print(f"preview ({args.preview_size}px) load: {t_pl:.0f} ms | {pimg.rgb.shape}")
    print(f"preview develop default: {t_pd:.0f} ms | heavy: {t_ph:.0f} ms | peak {peak_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
