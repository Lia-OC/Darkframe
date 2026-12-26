# GPU Acceleration (CUDA / CuPy) — Research & Implementation Notes

## 1. Sources & prior art reviewed

- darktable `src/iop/*` OpenCL pixelpipe and `src/common/dlopencl.c` — keeps the
  frame on-device between stages, per-module CPU fallback, tile/ROI based
  processing to bound device memory.
- RawTherapee `rtengine/` OpenCL code and its `procparams` style per-operation
  enable flags — the lesson adopted is *stage-level* fallback, not falling back
  the whole frame for one unsupported tool.
- LibRaw / rawpy documentation: RAW decoding remains CPU-side (LibRaw is not a
  GPU library); only the 13-stage develop pipeline is accelerated.
- CuPy 14.x docs: `cupyx.scipy.ndimage` is convenient but its generic filters
  are much slower than purpose-written kernels, and `cupy.matmul`/`@` needs
  cuBLASLt, which is absent from CUDA 10.x-era toolkits still on PATH on many
  developer machines. Elementwise kernels + NVRTC-only RawKernels have no such
  dependency.

## 2. Environment on the reference machine

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU, 8 GB (≈2.4 GB busy with desktop apps) |
| Python | 3.11.1 in project `.venv` |
| Packages added (optional runtime) | `cupy-cuda12x==14.3.0` (+ `cuda-bindings`, `cuda-core`, `cuda-pathfinder`, `nvmath-python`), `nvidia-cuda-runtime-cu12==12.9.79`, `nvidia-cuda-nvrtc-cu12==12.9.86` |
| System CUDA toolkit | only v10.1 on PATH — **not required**; CUDA 12 runtime + NVRTC come from the pip wheels |

Install command (uses `uv` because the venv has no `pip` module):

```bash
uv pip install --python .venv/Scripts/python.exe \
  cupy-cuda12x nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
```

The application still starts and renders without these packages; GPU support is
detected lazily and can be disabled with `DARKFRAME_GPU=0` or in Options.

## 3. Architecture (`darkframe/engine/gpu.py`, `gpu_pipeline.py`, `gpu_ops.py`)

- `gpu_pipeline.develop_gpu()` mirrors the 13 CPU stages stage-by-stage with the
  frame resident on the device. Stages without a GPU implementation (LCH,
  retouch spots/control points, portrait, Better Quality 2013 NLM, astro/moiré
  NR, straighten/perspective geometry) take a transparent CPU round-trip only
  when active, and are skipped entirely when they are no-ops.
- `pipeline.develop()` chooses GPU when `gpu.should_use(pixels)` is true
  (≥150 000 px, free VRAM ≥ max(160 MB, 64 B/px)); any exception (including
  WDDM `OutOfMemoryError`) is caught and the frame re-renders on the CPU so an
  edit can never fail because of GPU pressure. `info` reports `backend`,
  `gpu_device`, `elapsed_ms`.
- `gpu.set_enabled(bool)` persists through `QSettings` key `use_gpu` (default
  on). Options ▸ Graphics Acceleration shows device + free/total VRAM and can
  toggle it; the status bar shows a `GPU` / `CPU` pill with a tooltip naming
  the device and per-frame fallback. Switching backend clears inter-stage and
  before-render caches.
- No `@`/matmul is used: luminance and white-balance matrices are explicit
  elementwise multiply-adds, so only NVRTC is required (no cuBLASLt DLL).

## 4. Memory engineering (24 MP = 4016×6016×3 float32 = 290 MB per frame)

Early GPU full-res attempts OOM'd at ~1.74 GB allocated because
`linear_to_srgb_extended` and `apply_picture_control` kept 5–6 full-size
temporaries live, and the camera-look headroom plane was always allocated.
Changes:

1. **Row-chunked input/pointwise passes** (`_chunks(h, w, target=1M px)`):
   `linear_to_srgb_extended` writes into one preallocated output using
   ~12 MB chunk temporaries; `camera_look_tone` does the same (with a lazy
   headroom plane).
2. **In-place chunked pointwise stages** (`apply_lut_inplace`,
   `_s_curve_inplace`, `_saturation_inplace`, `_brightness_inplace`,
   `_hue_inplace`, `_highlight_shadow_inplace`, `_wb_levels_inplace`,
   `_curve_inplace`) — one buffer stays live through the whole Picture Control
   / Light & Color chain; `apply_levels_curves` processes chunks into one output.
3. **Headroom skip**: when no stage cache is present and neither Picture
   Control nor Light & Color highlight recovery is negative/positive, the
   290 MB headroom plane is not created at all. (With a stage cache it is still
   computed because the cached s5 frame may later be reused with other settings.)
4. **O(1) box filter** (`box_filter`, summed-area table in float32 above 1 MP,
   float64 below) replaces `cupyx.scipy.ndimage.uniform_filter` in guided
   filters. On a 6 MP half-res plane, k=251 drops from ~8–10 s to ~31 ms, making
   heavy full-res develop feasible and fast. Interior pixels match OpenCV
   `boxFilter` exactly; border mode matches `BORDER_REFLECT` via symmetric pad.
5. **Custom CUDA bicubic remap kernel** for lens geometry/lateral CA uses
   OpenCV's `a = -0.75` cubic weights and `BORDER_REFLECT` indexing — max
   difference vs CPU `cv2.remap` ≤0.006, mean ≤0.0002, removing a ~0.8 s CPU
   round-trip on 24 MP.

No memory pool limit is forced; the revised pipeline stays well below the
WDDM commit limit on the 8 GB laptop, and `gpu.free_pool()` remains available
for explicit release.

## 5. Measured performance & parity

Preview (1600 px long edge, DSC_3497.NEF, RTX 3070 Laptop):

| Recipe | CPU | GPU cold / warm | Notes |
| --- | --- | --- | --- |
| default adjustments | 137 ms | 21 ms / 7 ms | first run includes kernel compile |
| heavy recipe (ADL high, vivid PC clarity+sharp, NR, lens, geometry, sharpness) | 502 ms | 224 ms / 56–74 ms | per-stage profile: lens CPU 46 ms → GPU now removed |

Full-resolution 24 MP (DSC_3497.NEF, no stage cache):

| Recipe | CPU | GPU | Speed-up |
| --- | --- | --- | --- |
| default adjustments | ~2.4 s (build/peak-RSS benchmark) | **~0.19–0.23 s** | ~10–12× |
| heavy recipe | ~8.0 s | **~0.70–0.75 s** | ~10–11× |
| JPEG export (incl. RAW decode 1.9 s + JPEG encode) | — | 2.7 s total | GPU develop ≈0.2 s of that |

Per-section CPU↔GPU parity at 1000 px (max / mean absolute difference on [0,1]):

| Section | max diff | mean diff |
| --- | --- | --- |
| exposure | 0.0009 | 0.00004 |
| WB temperature / auto | 0.0009 | 0.00007 |
| ADL high | 0.0017 | 0.00011 |
| Picture Controls (standard/vivid/portrait/landscape/mono) | ≤0.0023 | ≤0.00015 |
| Levels, LCH | ≤0.0015 | ≤0.00009 |
| Light & Color | 0.0020 | 0.00015 |
| Color Booster | 0.0105 | 0.00009 |
| Sharpening | 0.0020 | 0.00011 |
| NR better | 0.0255 | 0.00074 |
| NR faster2013 (CPU fallback) | 0.0021 | 0.00007 |
| Lens vignette | 0.0009 | 0.00008 |
| Lens all (auto distortion + CA + vignette + PF + diffraction) | 0.0042 | 0.00017 |
| Geometry crop/rotate | 0.0009 | 0.00009 |

All differences are floating-point/order-of-operation or interpolation-kernel
differences; no visual artifacts were observed in before/after comparisons.

## 6. Validation on MIT-Adobe FiveK DNGs (cross-camera)

Downloaded the three public sample DNGs listed in the FiveK README (Nikon D70,
Leica M8, Canon EOS-1D Mark II):

| File | Size | Load | Full GPU default | Preview CPU vs GPU max diff | Auto-Edit scene |
| --- | --- | --- | --- | --- | --- |
| `a0001-jmac_DSC1459.dng` (D70) | 3040×2014 | 498 ms | 60 ms | 0.00087 | landscape (desert) |
| `a1384-dvf_095.dng` (M8) | 3920×2638 | 676 ms | 90 ms | 0.00098 | landscape (seaside) |
| `a4607-050801_080948__I2E5512.dng` (1D Mk II) | 3522×2348 | 666 ms | 70 ms | 0.00087 | portrait |

Rendered outputs look natural and properly exposed; FiveK DNGs decode through
LibRaw correctly (the raw files are darkened inputs that FiveK experts
retouch). QA also exposed and fixed two Auto-Edit false positives (see
`rd-pass-4.md`).

## 7. Limitations / future work

- CPU fallback for `better2013` NLM, astro/moiré NR, LCH, retouch, portrait,
  straighten/perspective — candidate GPU kernels (NLM especially).
- Full-res heavy still spends ~0.7 s mostly in ADL/local D-Lighting/sharpen;
  chunk target tuning (1M → 2–4 M px) or fewer full-frame spatial temporaries
  can reduce kernel-launch overhead.
- GPU-capable builds require CuPy + CUDA 12 runtime/NVRTC wheels (~hundreds of
  MB); packaging keeps it optional. The GPU test contract does not require a
  GPU present (toggles off cleanly).
- CuPy kernels compile on first use (NVRTC); warm preview after compile is
  7–74 ms depending on recipe.

## 8. Multi-vendor PyTorch backend (AMD / Intel / Apple, optional)

`gpu.py` probes CuPy/CUDA first (NVIDIA reference path). If CuPy is missing or
there is no CUDA device it tries PyTorch and selects, in order:
`torch.cuda` (CUDA or AMD ROCm/HIP; `torch.version.hip` labels it ROCm),
`torch.xpu` (Intel Arc/XPU), `torch_directml` (AMD/Intel Windows fallback,
device type `privateuseone`), Apple `mps`. `DARKFRAME_GPU_BACKEND=cupy|torch`
forces an engine and `DARKFRAME_TORCH_DEVICE=xpu|cuda|dml|mps|cpu` forces a device
(`cpu` is a developer/test mode only).

The PyTorch backend reuses the exact stage formulas in `gpu_ops.py` through
`torch_compat.py`, a small tensor layer implementing the CuPy API subset used
by the pipeline (`asarray/asnumpy`, clip/min/max/where/stack, symmetric pad,
LUT gather, `cupyx.scipy.ndimage.gaussian_filter` replacement via separable
reflect-padded conv2d, and a chunked bilateral filter matching the CUDA
kernel). Floating-point math stays float32. `gpu_pipeline` runs the same
13 stages; stages needing NVIDIA RawKernels (lens remap, straighten/perspective,
retouch, portrait, LCH, NLM, moiré) transparently CPU-roundtrip only when
active, exactly like the CuPy path. `torch_ops` is not a separate copy, so
quality fixes apply to both engines.

Install (source run):
- AMD Linux: PyTorch ROCm wheel from pytorch.org (e.g. `torch --index-url https://download.pytorch.org/whl/rocm6.x`).
- Intel Arc (Windows/Linux): PyTorch XPU wheel (Intel/PyTorch XPU index) — or DirectML.
- AMD/Intel Windows: `pip install torch-directml` plus a matching CPU torch build.
- Apple Silicon: standard macOS arm64 PyTorch wheel (MPS).

Validation on the reference machine (no AMD/Intel hardware present): the
full pipeline ran through `torch_compat` on forced CPU (`DARKFRAME_TORCH_DEVICE=cpu`,
`DARKFRAME_GPU_BACKEND=torch`) for a rich recipe (WB, EV, ADL, vivid PC with
clarity/levels/USM, LCH CPU fallback, lens CPU fallback, geometry rotate/crop,
spots/control points, portrait softening, NR better/camera-compatible, unsharp):
max diff **0.0039**, mean **0.00020**, p99 **0.0011** vs the CPU engine on a
D5600 RAW preview (synthetic 640×400 full-stage recipe: max **0.0055**, mean
**0.00038**). Device selection for ROCm/HIP, XPU, DirectML and MPS is covered by
mock tests; frozen builds keep the NVIDIA CuPy bundle and exclude the huge
vendor torch wheels (run from source or build a vendor-specific bundle for
AMD/Intel packaging).
