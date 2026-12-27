# Research Backlog

Techniques that were evaluated as promising but are not implemented yet, in
priority order. Each entry notes why it is deferred.

## 1. Neural / learned denoising for very high ISO (e.g. SCUNet, Restormer, NAFNet)

- **Status (2026-12-27)**: **IMPLEMENTED** — research + local benchmarks in
  [`neural-denoising.md`](neural-denoising.md). Auto-Edit now has an
  **AI Denoise** on/off toggle with selectable NAFNet width-32 (MIT) or NIND
  UNet (GPL-3.0) models, bundled under `darkframe/assets/models/`, running
  locally via ONNX Runtime DirectML (CPU/OpenCV fallback) at 50 % blend with
  classical fallback. See `MODELS.md` and `THIRD_PARTY_NOTICES.md`.
- **Why interesting**: BM3D-class classical methods top out around PSNR 31–33
  dB on synthetic σ=25; small learned models can exceed 34–35 dB and preserve
  texture better. Several compact models (≈1–5 M parameters) can run in ONNX
  Runtime on CPU or DirectML.
- **Why deferred**: model weights are large (tens of MB), introduce a new
  runtime dependency, and the GPLv3 distribution needs licence-clean
  weights. Synthetic-noise benchmarks overstate gains on real camera sensor
  noise, where Poisson shot noise in linear light matters; a proper evaluation
  needs a paired noisy/clean real-sensor dataset (e.g. SIDD).
- **Next step**: prototype an ONNX NAFNet-tiny on SIDD medium, compare against
  `better2013` (NLM) on real ISO 3200–12800 NEFs at 100 % crops.

## 2. Downsample-proxy non-local means — evaluated & rejected

- **Result**: 2× proxy NLM destroyed fine texture (texture retention 0.50–0.67,
  PSNR −1.5 to −3 dB) at only modest speedup; see
  `docs/research/denoising.md`.  Not pursued.

## 2b. Optional edge-aware (joint-guided) colour noise reduction

- **Why interesting**: guided chroma filtering (guide = luma) gave +0.4 dB
  PSNR and −4 % chroma RMSE vs Gaussian chroma blur in a prototype.
- **Why deferred**: 2–3× slower; modest gain.  Keep as a quality-mode option
  only if users ask for it.

## 3. Full 16-bit / float non-local means implementation

- **Why interesting**: OpenCV's `fastNlMeansDenoising` only accepts 8-bit
  images, which can band very smooth gradients when `luminance` is low.
- **Why deferred**: a float patch-distance NLM via box filters costs
  ≈(2·search+1)² box filters; too slow at 24 MP without GPU. Could be done with
  OpenCL/Compute Shader when a GPU backend is added.

## 4. ~~DCB / AMaZE default demosaic for "maximum quality" export~~ — IMPLEMENTED (DCB)

- **Done**: every supported LibRaw demosaic (DCB, DHT, PPG, AAHD, VNG,
  Linear, AHD) is selectable in the Export / Save As dialog ("RAW demosaic"),
  persisted in settings/presets and plumbed through `rawio.load_image`,
  `export.render_full`/`export_image` and batch export jobs.  Explicit
  algorithms run at full resolution before any resize (LibRaw's half-size
  path skips demosaicing).  Measured costs and quality evidence are in
  `docs/research/demosaicing.md` and `docs/algorithms/export-demosaic.md`.
- **Still deferred**: AMaZE (not compiled into the prebuilt rawpy/LibRaw
  wheel — requires GPL demosaic packs), and a "Quality preview" toggle for
  Develop itself.

## 5. BM3D-class collaborative filtering (CPU/GPU)

- **Why interesting**: BM3D remains the classical quality reference
  (PSNR ≈ 31.4 dB at σ=25 vs NLM ≈ 30.5 dB) and is excellent for chroma.
- **Why deferred**: high implementation complexity and runtime (seconds per
  megapixel on CPU); the marginal gain over tuned bilateral/NLM in the
  display-referred pipeline does not justify it yet.

## 6. Frequency-domain / wavelet highlight reconstruction (darktable-style)

- **Why interesting**: darktable's `highlight reconstruction` (Sigmoid / LCh /
  clip + "reconstruct colour" from neighbouring hues) handles strongly clipped
  coloured highlights better than LibRaw's spatial spread, which can leave
  magenta/cyan fringes when only one or two channels clip.
- **Why deferred**: LibRaw `Reconstruct(3)` plus the new shoulder already
  removes flat white clipping in the reference frames. A post-LibRaw chroma
  reconstruction pass on the `raw` buffer is a good next step once more
  clipped-highlight NEFs are available to tune against.

## 7. Perceptual (CIEDE2000) colour-difference regression tests — PARTIALLY IMPLEMENTED

- **Done**: `tests/test_color.py` implements CIEDE2000 (validated against
  Sharma, Wu & Dalal 2005 reference pairs) and checks generated ICC profiles
  against LittleCMS (ΔE2000 < 1 for all patches), sRGB round-trips and
  white-balance neutrality.
- **Still deferred**: a real colour-chart capture under controlled light for
  camera-profile calibration (synthetic patch tests are covered).

## 8. GPU (OpenCL / DirectML) preview pipeline

- **Why interesting**: the 24 MP default develop is ≈2 s CPU-bound; half-res
  preview is ≈0.2–0.3 s. A GPU path could make full-res edits interactive.
- **Why deferred**: Qt6/PySide6 + OpenCV OpenCL setup is environment-sensitive
  (drivers, crash risk on laptops); the current half-res preview architecture
  already keeps interaction responsive. Revisit after the CPU path is fully
  tuned and benchmarked.
