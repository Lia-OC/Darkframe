# Neural / Open-Source Denoising Research

Research date: 2026-12-27. Scope: what open-source denoiser could be added as an
option inside **Auto-Edit (Smart Enhance)**, what is licence-clean for a
GPL-3.0-or-later distribution, and how it would fit the existing pipeline.
**Implementation update (2026-12-27):** the recommended option is now
implemented — Auto-Edit (Smart Enhance) has an **AI Denoise** on/off toggle
with **NAFNet width-32 (MIT)** and **NIND UNet (GPL-3.0)** as individually
selectable models. Both ONNX models are bundled under
`darkframe/assets/models/` (NAFNet uses the verified compact FP16-storage
repack, 59 MB), inference runs through ONNX Runtime DirectML (CPU fallback)
with an OpenCV DNN CPU fallback, the blend defaults to 50 % scaled by
Auto-Edit Strength, and the adjustment tree stores `noise_reduction.ai_model`
/ `ai_blend` with classical values kept as a fallback. Credits are in the
About dialog, README, `THIRD_PARTY_NOTICES.md` and
`darkframe/assets/models/MODELS.md`. The scripted QA driver can exercise the
bundled model end-to-end with `DARKFRAME_QA_AI=1` (`--screenshot` adds
`09_ai_denoise.png` and logs the loaded ONNX provider).

## TL;DR

- **Best first implementation: NAFNet-SIDD-width32 (MIT)** as a static ONNX
  model, run with **ONNX Runtime + DirectML** on Windows (CPU fallback). This is
  the same model family darktable ships for its Neural Restore denoise task.
  Model package: 108.4 MB (117.3 MB ONNX); compact FP16-weight repack: 54 MB.
  Measured on the RTX 3070 Laptop: **0.15 s per 768x768 tile**, **0.87 s** for
  a 1600-px preview (6 tiles), **10.95 s** for a full 24 MP frame (70 tiles).
- **Second model option: NIND UNet-768 (GPL-3.0, 55 MB package)**. It is much
  faster (0.055 s/tile, 0.35 s preview, 4.24 s for 24 MP) and looked best at
  **50 % blend** on real D5600 ISO 12800 colour foliage, but it is more
  aggressive: on reference crops it smears fine texture and loses pixel
  fidelity. Keep it optional, not the default.
- **Do not replace the current classical path.** On D5600/card/park/other NEF
  reference crops with synthetic noise calibrated to D5600 high-ISO levels,
  current NLM (`better2013`, 50 %) and `camera_compatible` (50 %) beat both
  neural models on PSNR/SSIM and preserve more texture.
- **Neural is a visual/real-high-ISO complement, not a metric winner at 100 %.**
  Use a **blend of about 50 %** by default; 100 % produced the waxy/plastic
  look on both models and all test scenes. Offer it as an opt-in Auto-Edit
  mode, keep classical as Auto default, and fall back to classical when the
  model or runtime is absent.
- **Runtime footprint is small:** `onnxruntime-directml` 1.24.4 is ~68 MB
  installed (DirectML.dll 18 MB, onnxruntime.dll 21 MB) vs PyTorch, which the
  frozen build already excludes. Existing OpenCV 5.1 `cv2.dnn` can also load
  both opset-20 ONNX models with no new dependency, but CPU-only (same speed as
  ORT CPU: NAFNet 3.37 s/tile, NIND 1.62 s/tile), so it is only a fallback.
- **Next frontier (not first step): RAW-domain models** — RawNIND UtNet2 /
  Okeinla (GPL-3.0, already packaged as darktable ONNX models) or Sony
  Research's MIT self-supervised low-light RAW denoiser. These denoise and
  demosaic Bayer data jointly, but need raw CFA access before LibRaw's
  demosaic and camera normalization (black/white levels, WB), a bigger engine
  change.

## Licence-clean candidate matrix

| Candidate | Domain / training | Code / weight licence | Package size | Strengths | Caveats / fit |
| --- | --- | --- | --- | --- | --- |
| **NAFNet SIDD width-32** | Post-demosaic RGB, real smartphone noise (SIDD, MIT) | **MIT** code and weights; SIDD dataset MIT | 108.4 MB `.dtmodel` (117.3 MB ONNX); 54 MB compact FP16 repack | Proven in darktable 5.6+; permissive; fast on DirectML; 50 % blend preserves detail | 100 % over-smooths; trained on smartphone noise, not DSLR; needs 768x768 tiles |
| **NIND UNet-768** | Post-demosaic RGB, real camera noise (NIND/Wikimedia) | **GPL-3.0** (code, weights); data CC BY 4.0 / CC0 | 55.0 MB `.dtmodel` (59.1 MB ONNX) | Fastest tested; good on real ISO 12800 street at 50 %; GPL-compatible with this repo | Aggressive smoothing; poor PSNR on synthetic pairs; contrast/harshness at 100 % |
| **SCUNet** (Swin-Conv-UNet) | Blind RGB, synthetic + real data synthesis | **Apache-2.0** code; weights reported MIT via KAIR v1.0 release | ~72 MB fp32, 17.9 M params | Blind (no noise level); strong real-world denoise reputation; clean licence | Swin blocks heavier/slower; not yet benchmarked here; ONNX export/tiling needs validation |
| **Restormer** | Transformer, Gaussian + real RGB denoise | **MIT** (repo metadata; confirm checkpoint terms) | ~100 MB+, 26 M+ params | Strong benchmark scores | Heavy for interactive preview; ONNX/static-tile export and VRAM need work; not ideal |
| **DRUNet / FFDNet (KAIR)** | RGB, synthetic Gaussian, optional noise-level input | **MIT** KAIR toolkit | Small (FFDNet ~0.5 M) | Lightweight; σ/level input gives a natural strength dial | Synthetic-noise character; no real-sensor prior; not tested; check checkpoint terms |
| **SwinIR** | RGB Gaussian denoise, SR | Apache-2.0 | Medium | Strong on Gaussian benchmarks | Trained for Gaussian, not real camera noise; skip for Auto-Edit |
| **RawNIND UtNet2** (darktable-ai) | **Bayer RAW + demosaic**, real noisy/clean pairs | **GPL-3.0** code; weights dual GPL-3.0 + CC-BY-4.0 | 57.7 MB `.dtmodel` | Joint denoise/demosaic; open data; GPL-compatible | Bayer input 512x512 → 2x RGB 1024x1024 baked upsample; needs raw pipeline integration; academic code |
| **Okeinla 1.x** (darktable-ai) | **Bayer RAW + demosaic** (and linear RGB in 1.2) | **GPL-3.0-only**; NAFNet MIT notice; data CC BY-SA 4.0 | 108.8 MB `.dtmodel`; 29.2 M params | Newest open RAW model; strong on its own camera benchmark | Trained on Sony A7C II captures; generalisation to D5600 unproven; raw-domain work |
| **Sony raw_image_denoising** (CVPR 2025) | Self-supervised low-light RAW | **MIT** | Checkpoints in repo | Current OSS strong result on ELD per public showcase; permissive | Raw Bayer, noise modelling/normalisation needed; research code; not tested |
| **ELD / PMN / PMRID** | Raw / mobile RAW denoising | MIT / Apache-2.0 | Small–medium | Established open raw baselines | Older/extreme-low-light or mobile-specific; less compelling than above |
| **LED / UltraLED** | Calibration-free RAW denoise | **CC BY-NC 4.0** | — | Strong research | **Non-commercial licence — reject** for this GPL public repo |
| **BM3D reference** (Tampere) | Classical collaborative filtering | **Non-commercial research licence** | — | Classical quality reference | **Reject** for bundling; a clean-room or GPL implementation would be large work for marginal gain over tuned NLM |

Licence notes:
- NAFNet repository LICENSE is MIT; the upstream README lists pretrained
  weights alongside the MIT repo, and darktable-ai's model card records model
  **and** training data (SIDD) as MIT. Keep the NAFNet copyright/licence text
  and the SIDD notice with any redistributed weights.
- NIND weights are stated GPL-3.0; Darkframe is GPL-3.0-or-later, so that is
  compatible. Include the NIND licence/source notice if bundled.
- SCUNet's code is Apache-2.0; its weights are published first-party by the
  author in the KAIR v1.0 release (KAIR LICENSE is MIT). Verify the exact
  checkpoint URL/checksum before bundling.
- Always record model provenance in `THIRD_PARTY_NOTICES.md` and keep model
  weights out of git unless intentionally bundled via the build script.

## Measured results (C: drive test data only)

Environment: Windows 11, RTX 3070 Laptop 8 GB, Ryzen laptop CPU,
ONNX Runtime 1.24.4 `DirectMLExecutionProvider` + `CPUExecutionProvider`,
8 CPU threads, OpenCV 5.1.0.95. All test files were kept under `C:` only.
No SIDD/ELD/other test datasets were used as references; the models' training
data is noted only for provenance. Downloaded CC0 NEFs from raw.pixls.us were
used alongside local D5600 files.

Files used:
- Local D5600 (`C:\D5600`): `DSC_3108` (ISO 100), `DSC_3606` (ISO 900),
  `DSC_3113` (ISO 1000), `DSC_3476` (ISO 2800), `DSC_3538`/`DSC_3540`
  (ISO 2800), `DSC_3474` (ISO 3200), `DSC_3471` (ISO 5600).
- Local QA D5600 (`qa/sample_images`): `DSC_3497` (ISO 1100),
  `DSC_3500` (ISO 1600).
- Downloaded CC0 D5600: `DSC_0027`/`DSC_0028` (ISO 200 park/road),
  `2018-01-20_01-14_0792.NEF`/`...0793.NEF` (ISO 12800 street).
- Downloaded CC0 other NEFs: Nikon Z 6 ISO 100, Nikon D850 ISO 64.

Method: `rawio.load_image(path, max_side=1600)` -> `pipeline.develop` with
default adjustments -> 768x768 crop (highest structure energy; same crop per
comparison). Neural input is display-referred sRGB float RGB [0,1], matching
the darktable-ai demos (mirror-padded, 768 tile, 64 px overlap, core trimmed).
A 768x768 crop still needs 2x2 tiles with 64 px overlap (`step = 640`); a full
preview 1600x1068 needs 6 tiles; a 24 MP 6016x4016 frame needs 70 tiles.
Classical comparison used `ops.apply_noise_reduction` with color/moire/edge/
astro/sharpness zeroed, luminance 50 % unless noted.

### 1. Reference pairs: clean NEF + synthetic noise calibrated to D5600 high-ISO

Noise model: `sigma(lum) = s*(0.65 + 0.9*sqrt(lum))`, plus chroma noise
`0.45*sigma(lum)`, with `s` from real D5600 high-ISO crops (`DSC_3474` 0.0122
and `DSC_3471` 0.0153); measured noisy sigma 0.022–0.026. These are synthetic
noise pairs, not real paired captures.

Mean PSNR (dB) / luma SSIM / texture retention (Laplacian ratio, 1.0 = clean):

| Method | D5600 local refs (4 pairs) | CC0 D5600 park (3 pairs) | Z 6 + D850 refs (4 pairs) |
| --- | --- | --- | --- |
| Noisy input | 35.00 / .8586 / 1.26 | 34.69 / .9275 / 1.05 | 35.45 / .8714 / 1.47 |
| Classical `camera_compatible` 50 | **36.91 / .9261 / .99** | **35.22 / .9519 / .94** | **37.33 / .9308 / .99** |
| Classical `better2013` (NLM) 50 | **36.97 / .9267 / .97** | 35.13 / .9447 / .96 | 36.65 / .9211 / .90 |
| Classical `camera_compatible` 75 | 36.10 / .9343 / .80 | 33.09 / .9351 / .82 | — |
| Classical `better2013` 75 | 34.70 / .9065 / .73 | 31.68 / .8921 / .81 | — |
| NAFNet 50 % blend | 35.31 / .9145 / .87 | 32.12 / .9424 / .75 | 36.86 / .9226 / .99 |
| NAFNet 75 % blend | 33.81 / .9241 / .69 | 29.51 / .9236 / .62 | — |
| NAFNet 100 % | 31.99 / .9157 / .54 | 27.28 / .8827 / .50 | 34.97 / .9107 / .59 |
| NIND 50 % blend | 29.01 / .9011 / .97 | 28.27 / .9329 / .94 | 27.83 / .9037 / 1.07 |
| NIND 100 % | 23.41 / .8657 / .88 | 22.78 / .8909 / .89 | 22.09 / .8694 / 1.01 |

Interpretation: on clean-reference tests, the current classical denoisers
remain the pixel-fidelity winners. NAFNet 50 % is close to classical on the
Z 6/D850 pair (hardware/card/park refs are where it softens fine detail);
NAFNet 100 % and both NIND blends over-smooth. Visual review agreed:
- D5600 card/hardware ref: Better2013 50 % closest; NAFNet 50 % slightly soft;
  NAFNet 100 % patchy/blurred; NIND 100 % blurred.
- D5600 park ref: Better2013 50 % closest; NAFNet 50/100 % waxy/blurred;
  NIND 50 % keeps texture but harsher/contrastier.

### 2. Real D5600 high-ISO crops (no ground truth; no-reference measures)

Noise sigma = Immerkaer/MAD estimate on luma; lapstd = Laplacian standard
deviation of luma (texture + residual noise proxy). Lower sigma = cleaner;
lapstd should stay near the original if detail is retained.

| Crop | Original | Better2013 50 % | NAFNet 50 % | NAFNet 100 % | NIND 50 % | NIND 100 % |
| --- | --- | --- | --- | --- | --- | --- |
| `DSC_3471` ISO 5600 hardware (σ / lapstd) | .0153 / .3878 | .0096 / .3434 | .0101 / .3249 | .0047 / .2729 | .0088 / .3459 | .0021 / .3301 |
| CC0 `0792` ISO 12800 street (σ / lapstd) | .0196 / .4220 | .0123 / .3829 | .0117 / .3211 | .0037 / .2401 | .0104 / .3610 | .0004 / .3346 |

Visual review of the 100 % montages (D5600 ISO 5600 hardware and ISO 12800
street):
- **NIND 50 %** gave the best perceived balance on both real crops — cleaner
  than the original and Better2013 50 %, with cables/fins/leaves still readable.
  NIND 100 % was smooth but started flattening fine texture.
- **NAFNet 50 %** was clean but softer than NIND 50 %; **NAFNet 100 %** was the
  most over-smoothed/flattened (slightly waxy on dark surfaces).
- **Better2013 50 %** was conservative: least smoothing, more residual grain.
- No severe colour shift or tile seams were seen on either model.

### 3. Runtime and footprint (RTX 3070 Laptop, DirectML)

| Metric | NAFNet width-32 | NIND UNet-768 |
| --- | --- | --- |
| Model package / ONNX size | 108.4 MB / 117.3 MB | 55.0 MB / 59.1 MB |
| Session load (DirectML) | 2.16 s | 0.40 s |
| Single 768 tile, warm (DML) | 0.15 s | 0.055 s |
| Preview 1600x1068, 6 tiles (DML) | **0.87 s** | **0.35 s** |
| Full 24 MP 6016x4016, 70 tiles (DML) | **10.95 s** | **4.24 s** |
| Session load (CPU) | 0.67 s | 0.11 s |
| Single 768 tile (CPU, ORT) | ~3.4 s | ~1.85 s |
| Preview 1600x1068 (CPU) | 23.7 s | 10.1 s |
| Full 24 MP (CPU, extrapolated) | ~4 min | ~2 min |
| `cv2.dnn` 768 tile (CPU, OpenCV 5.1) | 3.37 s | 1.62 s |
| `onnxruntime-directml` install size | \~68 MB total (DML.dll 18 MB, ORT.dll 21 MB) | same runtime |

Takeaways: DirectML makes neural preview interactive (~1 s NAFNet, ~0.35 s
NIND) and full export practical (~11 s / ~4 s for 24 MP). CPU-only is fine
for export but too slow for interactive preview; the app should either gate
the neural preview option to a GPU provider or warn/route CPU-only runs to
classical preview and neural export. DirectML works on any DX12 GPU
(NVIDIA/AMD/Intel on Windows), matching the portable-GPU goal.

## Recommended Auto-Edit integration

### User experience

Keep everything in the existing **Auto-Edit (Smart Enhance)** tab; manual Edit
stays manual. Add one control, e.g.:

```
Denoise:  [ Auto (classical) v ]
```

options:
1. **Auto (classical)** — current behaviour, default; no model needed.
2. **AI — NAFNet (balanced)** — 50 % blend, recommended neural option.
3. **AI — NIND (fast / strong)** — 50 % blend, optional second model.
4. **Off / Classical only** — no automatic NR proposal.

Behaviour:
- `Auto (classical)` keeps the current noise-score rule and sets
  `noise_reduction.method = "camera_compatible"`, lum/col/edge as today.
- Neural modes still use `auto_edit`'s noise detection and scene damping:
  only propose NR when noise is detected (or low-light), and pass the
  proposed strength through the same `strength` scaling. Neural mode sets
  `luminance`/`color` to 0 (avoid double filtering) and records
  `ai_model` + `ai_blend` in `noise_reduction`; the neural result is blended
  `orig*(1-b) + neural*b` with a default `b = 0.50` (expose a slider only if
  needed; 75–100 % was consistently too smooth in tests).
- If the chosen model/runtime is missing, do not fail: fall back to
  `camera_compatible`, note "AI denoise unavailable — classical NR used" in
  the Auto-Edit proposal summary, and show an install hint (local file import
  only).
- Batch Auto-Edit uses the same mode. When neural is selected, batch jobs
  should serialize inference through one cached session (or cap workers to 1)
  rather than creating one ONNX session per worker.
- Requirement: No networking. Never download models in-app. Provide an
  **Import AI model…** local file picker (or document dropping the `.onnx` /
  `.dtmodel` into `%LOCALAPPDATA%\Darkframe\models\<id>\`) and ship notices.

### Adjustment / pipeline representation

- Add `noise_reduction["ai_model"]` (string, default `""` / `"classical"`)
  and `noise_reduction["ai_blend"]` (0–100, default 50) to
  `default_adjustments()` and `normalize()` (clamp/whitelist, ignore unknown
  model ids gracefully). This keeps the serialized XMP sidecar backwards
  compatible and makes neural NR non-destructive/undoable like every other
  edit.
- `ops.apply_noise_reduction`: if `ai_model` is active and `ai_blend > 0`,
  call a new `engine/neural_denoise.py` service, blend with the input, and
  skip the luma/chroma/edge NN branches (optional mild chroma cleanup may be
  kept if tests show a benefit); keep `astro`, `moire`, `sharpness` semantics.
- `gpu_pipeline.py`: treat neural mode as a pipeline boundary. Either return
  `None` from `G.apply_noise_reduction` (existing CPU fallback path converts
  to/from GPU — avoid if possible) or better, run neural tiling on the CPU
  copy/ORT buffer and upload the blended result once; keep GPU parity tests
  aware of the neural bypass.
- `engine/neural_denoise.py`: no network imports/URLs (remember
  `tests/test_no_network.py` statically scans `darkframe/`); optional guarded
  `import onnxruntime`; provider priority
  `CUDAExecutionProvider` (if an ORT-GPU build is present) ->
  `DmlExecutionProvider` -> `CPUExecutionProvider`; expose capability
  `available_model()/available_provider()` to UI; cache the loaded session
  (LRU 1–2 models) behind a lock; build input as float32 RGB [0,1] sRGB
  `NCHW`; reflect-pad; static tile 768, overlap 64, step 640, trim core;
  clip output; reuse buffers/row bands for 45 MP+ frames; do not hold two
  full-size float copies if avoidable.
- Model manifest: `{id, name, file, tile, overlap, blend_default, license,
  source}` in a small JSON next to the ONNX; validate file exists and shape
  `[1,3,768,768]`; store models under `%LOCALAPPDATA%\Darkframe\models\` or
  bundle via build script. Do not put model URLs in `darkframe/` source.
- Auto-Edit signals/API: add a denoise mode argument to
  `autoEditAnalyzeRequested/autoEditApplyRequested/autoEditBatchRequested`
  (or a small options object) and thread it through `MainWindow._run_auto_edit`
  / `_run_batch_auto_edit` -> `auto_edit.propose_edits(..., denoise_mode=...)`.
  Keep existing call signatures backward-compatible with default
  `"classical"` so current tests and saved callers keep working.
- Frozen build: add `onnxruntime-directml` to `Darkframe.spec` optional
  collects only (not `torch`, which is still excluded). Bundle NAFNet ONNX
  (prefer official darktable-ai package or verify a compact repack checksum)
  plus its MIT notice; model file adds ~108–117 MB, ORT ~68 MB (expect the
  frozen folder to grow from ~659 MB to roughly ~0.85 GB). If installer size
  matters, ship without models and let users import a local file; keep a
  one-click documented manual download path outside the app (no network
  calls in darkframe).
- Tests: mocked/tiny ONNX session tests for tiling/seam blending, provider
  fallback, missing model/runtime fallback, strength 0/50/100, Auto-Edit
  proposal fields and XMP round-trip, batch serialization, no-network static
  scan, and an optional integration test skipped when no model file is
  present. Add a manual QA checklist on D5600 ISO 3200–12800 crops.

### Suggested phasing

1. **Phase 1 (recommended next build):** NAFNet MIT model only, optional
   ONNX Runtime DirectML, Auto-Edit dropdown with Auto (classical) / AI
   NAFNet; 50 % blend; fallback; tests; notices; benchmark on D5600 ISO
   3200–12800. This is the best licence/quality/speed balance and mirrors what
   darktable already proved.
2. **Phase 2:** add optional NIND (GPL-3.0) or SCUNet (Apache-2.0) as
   selectable models behind the same registry; measure on real NEFs; consider
   a 25–40 % blend for NIND to limit texture changes.
3. **Phase 3:** investigate RAW-domain Bayer denoise (RawNIND/Okeinla/Sony
   MIT raw model) before LibRaw demosaic for extreme low light. This requires
   raw CFA extraction, camera black/white/WB normalization and demosaic
   replacement — do not mix it into the image-space Auto-Edit path.

## Alternatives / why not pick others first

- **SCUNet** is the strongest untested open option worth evaluating next
  (Apache-2.0 code, MIT-reported weights, blind no noise level). Its Swin
  blocks make it heavier than NAFNet; export an ONNX and benchmark on D5600
  ISO 12800 before committing.
- **Restormer** has strong published numbers but is large/slow; it is better
  suited as an optional export-only "maximum quality" model than an
  interactive preview default, if ever added.
- **DRUNet/FFDNet** are lightweight and have a σ input, but are trained for
  synthetic Gaussian noise; real D5600 sensor noise is Poisson–Gaussian in
  linear RAW and display-referred after the camera look, so a synthetic
  Gaussian trainer is a weaker match than NAFNet/NIND.
- **SwinIR / DnCNN** are Gaussian-noise restoration models; not appropriate
  for real camera noise in Auto-Edit.
- **BM3D reference**: quality reference, but Tampere's licence is
  non-commercial/academic; cannot bundle it in a public GPL distribution.
  Implementing a clean-room BM3D is possible, but current tuned NLM beats it
  in the display pipeline on D5600 reference tests and costs less work.
- **LED / UltraLED**: promising research but CC BY-NC 4.0; unsuitable.
- **Commercial (DxO DeepPRIME, Topaz, Adobe Lightroom AI Denoise)**: not
  open source and not embeddable.
- **Raw-domain open models**: RawNIND/Okeinla/Sony raw_image_denoising are
  the right long-term answer for extreme low-light/very high ISO; they are
  licence-clean (GPL-3.0/MIT) but are a separate RAW-stage project.

## References

- NAFNet: *Simple Baselines for Image Restoration* (ECCV 2022)
  https://arxiv.org/abs/2204.04676 ; code/weights MIT
  https://github.com/megvii-research/NAFNet ; darktable-ai model card
  https://github.com/darktable-org/darktable-ai/blob/master/models/denoise-nafnet/README.md
- SIDD: *A High-Quality Denoising Dataset for Smartphone Cameras* (CVPR 2018),
  MIT licence https://abdokamel.github.io/sidd/
- NIND: *Natural Image Noise Dataset* (CVPRW 2019)
  https://arxiv.org/abs/1906.00270 ; code/weights GPL-3.0
  https://github.com/trougnouf/nind-denoise ; darktable-ai model card
  https://github.com/darktable-org/darktable-ai/blob/master/models/denoise-nind/README.md
- SCUNet: *Practical Blind Image Denoising via Swin-Conv-UNet and Data
  Synthesis* (Machine Intelligence Research 2023)
  https://arxiv.org/abs/2203.13278 ; Apache-2.0 code
  https://github.com/cszn/SCUNet ; KAIR MIT release
  https://github.com/cszn/KAIR
- Restormer: *Efficient Transformer for High-Resolution Image Restoration*
  (CVPR 2022) https://github.com/swz30/Restormer
- RawNIND: *Learning Joint Denoising, Demosaicing, and Compression from the
  Raw Natural Image Noise Dataset* (2025) https://arxiv.org/abs/2501.08924 ;
  GPL-3.0 code/weights https://github.com/trougnouf/rawnind_jddc ; darktable-ai
  model card
  https://github.com/darktable-org/darktable-ai/blob/master/models/rawdenoise-nind/README.md
- Okeinla: GPL-3.0 raw denoiser https://github.com/AyedaOk/okeinla ; darktable-ai
  model card
  https://github.com/darktable-org/darktable-ai/blob/master/models/rawdenoise-okeinla/README.md
- Sony Research raw denoising: *Noise Modeling in One Hour* (CVPR 2025)
  https://arxiv.org/abs/2505.00045 ; MIT
  https://github.com/SonyResearch/raw_image_denoising
- ELD: *A Physics-Based Noise Formation Model for Extreme Low-Light Raw
  Denoising* (CVPR 2020 / TPAMI 2021) https://github.com/Vandermode/ELD
- PMRID: *Practical Deep Raw Image Denoising on Mobile Devices* (ECCV 2020)
  Apache-2.0 https://github.com/MegEngine/PMRID
- PMN: *Learnability Enhancement for Low-light Raw Denoising* (TPAMI 2023)
  Apache-2.0 https://github.com/megvii-research/PMN
- darktable AI runtime notes (ONNX Runtime, execution providers, tiling,
  models): https://docs.darktable.org/usermanual/5.6/en/special-topics/ai/how-ai-works/
- darktable-ai release assets (NAFNet 108.4 MB, NIND 55.0 MB, RawNIND
  57.7 MB, Okeinla 108.8 MB): https://github.com/darktable-org/darktable-ai/releases/tag/release-5.8.0
- Compact NAFNet FP16-storage repack (54.04 MB, third-party; verify before
  bundling): https://huggingface.co/strangelab/NAFNet-Compact-Darktable
- ONNX Runtime (MIT): https://onnxruntime.ai/ ; OpenCV DNN:
  https://docs.opencv.org/4.x/d6/d0f/group__dnn.html
- CC0 raw.pixls.us NEF samples used for local benchmarks:
  https://raw.pixls.us/
