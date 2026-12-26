# R&D Pass 4 — CUDA Engine, Detection Fixes, FiveK QA & Usability

All work remains local (no external publication); commits stay in the local
repository. This pass follows the master directive to substantially improve
the engine, add GPU acceleration, and fix Auto-Edit scene detection (including
computer motherboards such as the EVGA SR-2).

## 1. GPU-accelerated develop engine

Implemented CUDA acceleration via CuPy with automatic per-frame fallback; see
[`gpu-acceleration.md`](gpu-acceleration.md) for kernel details, memory
engineering, parity table and benchmarks.

- Optional dependencies installed into `.venv` with `uv`: `cupy-cuda12x 14.3.0`,
  `nvidia-cuda-runtime-cu12 12.9.79`, `nvidia-cuda-nvrtc-cu12 12.9.86`.
  System CUDA toolkit is not required; no matmul/cuBLASLt dependency.
- Full 13-stage pipeline mirror on GPU, in-place row-chunked pointwise passes,
  summed-area-table box filter (guided filters ~250× faster than cupyx
  `uniform_filter` at large radii), custom bicubic lens remap kernel.
- Full-res 24 MP default: **~0.19–0.23 s GPU vs ~2.4 s CPU**; heavy recipe
  **~0.70–0.75 s vs ~8.0 s**. Preview 1600 px: default 137→21 ms (7 ms warm),
  heavy 502→~65–114 ms.
- CPU↔GPU parity verified per section (max diff 0.0007–0.026, mean ≤0.0007;
  lens max ≤0.006; no visual artefacts). GPU OOM/kernel errors re-render on
  CPU transparently.
- UI: Options ▸ **Graphics Acceleration** group (device, free/total VRAM,
  enable checkbox, fallback note); persistent `use_gpu` setting; status-bar
  `GPU`/`CPU` pill with device + per-frame develop timing tooltip; backend
  switch clears stage/before caches and refreshes preview. `DARKFRAME_GPU=0`
  remains a hard environment override.

## 2. Auto-Edit scene detection fixes

Validated against all 8 `C:\D5600` NEFs (rendered display image, as the app
does) and three MIT-Adobe FiveK DNGs:

- **Hardware/motherboard**: `hardware_detected` now correctly True for all
  D5600 computer-hardware shots (DSC_3108 cooler/radiator, DSC_3471/3474/3476
  GPU interior, DSC_3538/3540 EVGA SR-2 motherboards, DSC_3606 GPU/panel) and
  False for the Pokémon slab card (DSC_3113). The two actual motherboard photos
  are classified `macro_product` + `hardware_detected=True`, no card crop or
  tilt.
- **Warm-rock false portrait**: a FiveK desert photo (warm orange sandstone)
  passed the tightened YCrCb/HSV skin mask with 78% coverage and was classified
  `portrait`. Added a **skin texture smoothness gate** (mean |Laplacian| inside
  the skin mask ≤18) — desert rock measures ~27, the FiveK backlit portrait
  ~5; portrait classification preserved.
- **Textured landscape false card**: the same desert photo matched
  `text_density≥0.55 & p50≥0.56 & sat<0.35`, classifying as `card_document`
  with a false +1.1° tilt. That rule now also requires `paper_frac≥0.18`,
  `edge_density≤0.075`, no landscape cue and no hardware evidence. Tilt is
  reported/applied only when a card/document scene is actually detected.
- **Arid landscape cue**: added `sky_frac≥0.20 and mean_sat≥0.28` so bright
  desert/rock scenes without detectable green foliage classify as `landscape`.
- FiveK DNG QA now: a0001 desert → landscape, a1384 seaside → landscape,
  a4607 mother+baby → portrait.

## 3. Regression tests added

- `tests/test_engine.py::test_auto_edit_desert_rock_is_not_skin_or_card` —
  synthetic warm textured sky/rock scene (>50% old skin mask) must be
  landscape, not portrait/card, no straighten.
- `tests/test_improvements.py::test_gpu_status_toggle_contract` —
  disable toggle contract without requiring CUDA hardware.
- `tests/test_ui.py` / `test_improvements.py` preferences tests assert the new
  `use_gpu` value and GPU status label.

## 4. QC status

- Full test suite: **119 passed** (`QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe -m pytest tests/ -q`), including
  the new Auto-Edit and GPU-preference tests and the full UI workflow suite.
- Fixed during full-suite QC: the GPU `s10` stage-cache fast path originally
  returned the cached s10 frame directly, skipping stages 11–13 (retouch
  control points, portrait, detail). Stages 11–13 now run through a shared
  `_post_s10_stages()` helper for both cached and uncached paths, matching the
  CPU pipeline (regression covered by `tests/test_ui.py::test_control_points_and_spots`).
- The earlier offscreen UI crash (two sequential MainWindow preview tests) is
  resolved by keeping `cv2.imdecode` out of the thumbnail worker path (Pillow
  embedded-JPEG decode; see `rd-pass-3.md`); targeted filmstrip/auto-edit UI
  slice passes cleanly.
- Full-res JPEG export on 24 MP with GPU enabled produces a valid 6016×4016
  image in 2.7 s (including RAW decode + JPEG encode).

## 5. Packaging & frozen GPU verification (v0.5.0)

- PyInstaller `Darkframe.spec` now bundles the optional CUDA/CuPy runtime
  when installed in the build venv: `cupy`, `cupy_backends`, `cupyx`, `cuda`,
  the `nvidia/cuda_nvrtc` + `cuda_runtime` DLLs at the bundle root, and the
  hash-mangled MSVC runtime DLLs from `*.libs` (`msvcp140-<hash>.dll` required
  by `cupy/_core/*.pyd`). `graphlib` was added to hiddenimports for
  `cuda.pathfinder`.
- Built `dist/Darkframe/Darkframe.exe` — v0.5.0, 12.2 MB launcher,
  648 MB folder including CUDA runtime. Launching the frozen exe offscreen
  with the QA screenshot sequence logs:
  `GPU probe: CUDA ready — NVIDIA GeForce RTX 3070 Laptop GPU (7128/8191 MB free)`
  and completes all 8 QA screenshots with no GPU fallback warnings.
- CPU-only installs still build without CuPy (spec guards collection with
  `try/except`) and run the CPU engine.

## 6. Outstanding opportunities

See `gpu-acceleration.md §7` and `backlog.md`: GPU NLM, GPU portrait/retouch,
chunk-size tuning, optional CuPy packaging, fast guided-filter backlog items.
