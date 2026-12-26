# R&D pass 6 — Multi-vendor GPU acceleration (AMD / Intel / Apple)

Date: 2026-12-23.  Goal: keep the NVIDIA CuPy engine as the fastest reference
path while adding optional GPU acceleration for AMD, Intel and Apple GPUs
without any vendor hardware present on the development machine.

## Backend selection

`darkframe/engine/gpu.py` now probes two engines:

1. **CuPy / CUDA** (existing, preferred on NVIDIA).  Unchanged kernels in
   `gpu_ops.py`; the probe behaviour and status fields are preserved.
2. **PyTorch** (optional):
   - `torch.cuda` → NVIDIA CUDA when CuPy is absent, or **AMD ROCm/HIP** on
     Linux (`torch.version.hip` is reported in the label).
   - `torch.xpu` → **Intel Arc / XPU**.
   - `torch_directml` → **DirectML** for AMD/Intel on Windows (device type
     `privateuseone`).
   - `torch.backends.mps` → **Apple Silicon MPS**.

Auto order: CuPy/CUDA → PyTorch CUDA/ROCm → Intel XPU → DirectML → MPS.
Environment overrides: `DARKFRAME_GPU_BACKEND=cupy|torch`,
`DARKFRAME_TORCH_DEVICE=xpu|cuda|dml|mps|cpu` (`cpu` is a dev/test mode that runs
the full torch backend on CPU for parity testing).  `DARKFRAME_GPU=0` still
disables everything.

`GpuStatus` gains `backend` (e.g. `"PyTorch XPU"`, `"CuPy CUDA"`); status-bar
tooltips include both the backend and device name; Options ▸ Graphics
Acceleration shows backend + free/total memory (or just device when the
runtime cannot report memory, as on MPS/DirectML).  Memory-aware
`should_use`, `free_pool` and `trim_pool` work for both engines
(`torch.cuda/xpu/mps` cache clearing); cooldown/failure fallback is shared.

## How one stage implementation serves both backends

`gpu_ops.py` now imports the active array module (`gpu.array_module()`):
CuPy on NVIDIA or `darkframe/engine/torch_compat.py` on PyTorch.  `gpu_pipeline`
runs the same 13-stage code on both.  `torch_compat` implements the CuPy API
subset the engine uses on top of float32 torch tensors:

- `asarray/asnumpy/array/ascontiguousarray`, dtype constants and casting,
  elementwise math (`clip`, `maximum`, `minimum`, `where`, `stack`,
  `concatenate`, `exp/sqrt/tan/floor/abs/power`, `mod`).
- LUT gather (`_apply_lut_raw` semantics), symmetric padding for box filters
  (matches OpenCV `BORDER_REFLECT`), `cumsum`, `broadcast_to`, `rot90`.
- `cupyx.scipy.ndimage.gaussian_filter` replacement: separable reflect-padded
  conv2d with automatic downsample for large sigma (for clarity/local
  D-Lighting/chroma NR/USM).
- Chunked 2-D bilateral filter matching the CUDA kernel math and border clamp.
- Stages that depend on NVIDIA RawKernels (lens remap, straighten/perspective,
  retouch spots/control points, portrait, LCH, NLM/astro/moiré NR) transparently
  take the existing CPU round-trip only when active, just as in the CuPy path.

`gpu_ops` was made backend-agnostic with small helpers for element count and
`_F32` scalar typing; NVIDIA `.astype`/`.copy` calls work via torch method
compatibility in `torch_compat`.  No stage logic was duplicated, so all pass-5
quality fixes (clarity, guided filter, picture control, NR cap, etc.) apply to
both vendors.

## Validation without AMD/Intel hardware

The test machine has an RTX 3070 (CuPy path) and no AMD/Intel GPU.  We installed
`torch==2.16.0+cpu` and forced the full torch backend through CPU:

- `tools/check_torch_parity.py` runs a rich recipe (WB, EV, ADL, vivid Picture
  Control with clarity/levels/USM, LCH CPU fallback, lens CPU fallback,
  geometry rotation+crop, spots/control points, portrait skin softening, NR
  camera-compatible/better, unsharp mask) on a synthetic 640×400 frame against
  the CPU engine: **max 0.0055, mean 0.00038, p99 0.0020**.
- Real D5600 RAW preview (DSC_3497.NEF, 720 px) with lens, straighten/crop,
  LCH, retouch spots/control points, portrait, NR, unsharp and vivid PC:
  **max 0.0039, mean 0.00020, p99 0.0011**.
- NVIDIA CuPy parity re-run after the refactor on the synthetic recipe:
  **max 0.00549, mean 0.000377** — unchanged from pass 5.
- New pytest checks: `test_torch_device_selection_rocm_xpu_directml_and_mps`
  mocks fake torch modules to verify ROCm/HIP, XPU, DirectML and MPS selection
  and clean failure reasons; `test_torch_backend_cpu_subprocess_pipeline_parity`
  runs the helper in a subprocess with torch forced on CPU (skipped when torch
  is not installed) and asserts the parity thresholds and GPU/Torch backend
  metadata.

## Packaging / requirements

- Source install for AMD/Intel/Apple: install a PyTorch build matching the
  vendor runtime (ROCm wheel on Linux AMD, XPU or `torch-directml` on Windows
  Intel, CPU/ROCm-compatible `torch-directml` on Windows AMD, standard macOS
  arm64 wheel for MPS).  CuPy/NVIDIA wheels remain optional.
- The frozen build created here (`Darkframe.spec`) bundles CuPy/CUDA for
  NVIDIA and excludes the large vendor PyTorch wheels by default so the
  NVIDIA distribution stays ~650 MB instead of bundling multi-GB torch stacks;
  AMD/Intel packaging can build a vendor-specific frozen bundle or run from
  source.  The PyTorch backend is fully optional and never imported on the
  CuPy path.
- No network access is introduced; all code remains local-only.

## Files

- `darkframe/engine/torch_compat.py` (new): CuPy-compatible PyTorch tensor layer.
- `darkframe/engine/gpu.py`: two-engine probe, vendor selection, status/backend
  API, memory/pool helpers for torch, env overrides, test reset helper.
- `darkframe/engine/gpu_ops.py`: backend-agnostic array module + torch bilateral
  + element-count/scalar helpers.
- `darkframe/engine/gpu_pipeline.py`: lazy `gpu_ops` import, backend metadata,
  CPU fallback for CUDA-only lens remap.
- `darkframe/ui/dialogs.py`, `darkframe/ui/main_window.py`: backend-aware labels,
  tooltips and preferences note.
- `tools/check_torch_parity.py` (new): CPU-forced torch pipeline parity check.
- `tests/test_improvements.py`: vendor-selection mock test and subprocess
  torch parity test.
- `Darkframe.spec`: exclude vendor torch wheels from the default frozen
  NVIDIA build.
