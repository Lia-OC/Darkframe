# Performance Baselines

All numbers measured on the development machine (Windows 11, Python 3.11,
OpenCV 5.1, rawpy/LibRaw) using `tools/bench_pipeline.py` unless noted.  Run
the benchmark on an idle machine; absolute values vary with CPU/memory
contention, compare ratios.

## Pipeline — 24 MP Nikon D5600 (`qa/sample_images/DSC_3497.NEF`)

| Step | Before R&D pass | After R&D pass | Peak working set (after) |
| --- | ---: | ---: | ---: |
| RAW load (full size) | ≈1.5 s (Clip) | **1 934 ms** (Reconstruct 3 + scale) | 451 MB |
| Full-res develop — all sections disabled | 1 556 ms | **1 061 ms** | 875 MB |
| Full-res develop — default | 3 475 ms | **2 381 ms** (−31 %) | 1 695 MB |
| Full-res develop — heavy recipe* | **crashed (OOM)** | **8 047 ms** | 3 084 MB |
| Preview load (max_side 1600) | — | 912 ms | — |
| Preview develop (1600 px) — default | — | **167 ms** | — |
| Preview develop (1600 px) — heavy | — | 631 ms | — |

\* heavy = exposure +0.4 EV, auto WB, Picture Control Vivid + clarity 25,
Active D-Lighting Normal, auto distortion + vignette 50, NR better (lum 30 /
colour 30), unsharp mask 40 @ 1.0 px.  The old code raised
`cv2.error: Insufficient memory` (289 923 072-byte allocation in
`_scale_by_2d` via `local_dlighting`) on this recipe at 24 MP with ~3.7 GB
commit available; the refactor brings the peak to ≈3.1 GB and completes.

The `StageCache` was disabled in these measurements (plain `develop` calls).
With the cache, editing Detail/Retouch on a cached 24 MP frame reuses the
stage-10 checkpoint and skips stages 1–10 (see `pipeline.py`).

## Component micro-benchmarks

| Operation | Frame | Before | After | Notes |
| --- | --- | ---: | ---: | --- |
| `apply_adl` (normal) | 1600 px preview | — | ≈1.5× faster | golden identical |
| `highlight_shadow` | 1600 px preview | — | ≈1.35× faster | golden identical |
| `apply_levels_curves` | preview | — | LUT path | golden identical |
| `local_dlighting` | 24 MP | OOM | in-place | golden identical |
| Lens corrections | 24 MP | full-frame grids | 2-D remap maps | golden diff ≤1.2e-5 |
| Denoise `better` | 0.27 MP crop | 10 ms | 10 ms | +0.4–0.7 dB PSNR |
| Denoise `better2013` (NLM) | 0.27 MP crop | 120–128 ms | **45–54 ms** | ≈2.5× faster, better PSNR |
| Denoise `faster` | 0.27 MP crop | 6–8 ms | 6–7 ms | better quality |
| `luma_usm` vs RGB `usm` | 0.27 MP crop | ~same | ~same | 3.7× less chroma error |

## Historical demosaic / highlight decode timings (full 24 MP)

| Test | Timing |
| --- | --- |
| AHD / DHT / PPG / DCB / AAHD / VNG decode | 1.82 / 1.87 / 1.29 / 5.34 / 8.49 / 4.84 s |
| Highlight modes on DSC_3474 (Clip / Blend / Rec3 / Rec5 / Rec7 / Rec9) | 1.74 / 1.97 / 2.26 / 3.21 / 6.46 / 13.45 s |

## Export demosaic option & batch memory guard (second R&D pass)

| Export (DSC_3497.NEF, JPEG q92) | Time | Output |
| --- | ---: | --- |
| Full resolution — default | 5.98 s | 6016×4016, 6.9 MB |
| Full resolution — DCB | 9.61 s | 6016×4016, 6.9 MB |
| Long edge 2048 — default (fast half decode) | 1.27 s | 2048×1367 |
| Long edge 2048 — explicit AHD (full decode) | 2.39 s | 2048×1367 |
| Long edge 2048 — DCB (full decode) | 6.23 s | 2048×1367 |

`BatchExportWorker` now caps default concurrency by available commit charge:
`workers = min(4, cores // 2, max(1, (avail_commit - 1.5 GB) // 1.5 GB))`
(`darkframe/ui/workers.py::_auto_export_workers`), so a batch of 24 MP exports
cannot OOM a low-memory machine.  A 32 GB-free machine still runs 4 workers;
≈6 GB free commit drops to 3; ≤4.5 GB free commit runs 1.

## How to reproduce

```bash
.venv/Scripts/python.exe tools/bench_pipeline.py
.venv/Scripts/python.exe tools/bench_denoise.py --nef C:/D5600/DSC_3538.NEF --strengths 30,50,75
.venv/Scripts/python.exe tools/bench_demosaic.py --nef C:/D5600/DSC_3538.NEF
```

`tools/bench_pipeline.py` prints wall-clock ms and Windows peak working-set
via `K32GetProcessMemoryInfo` (falls back to `ru_maxrss` on POSIX).
