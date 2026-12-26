# Demosaicing — Research & Evaluation

## Sources studied

- Menon, D., Calvagno, G. *Color image demosaicking: An overview.* Signal
  Processing: Image Communication 26(8–9), 2011.
  https://dl.acm.org/doi/10.1016/j.image.2011.04.003
  (PDF: https://sites.units.it/ramponi/teaching/DIP/DIPmaterials/z07_Demosaicking_Color_image_demosaicking_An_overview.pdf)
- Malvar, H.S., He, L., Cutler, R. *High-quality linear interpolation for
  demosaicing of Bayer-patterned color images.* ICASSP 2004.
  https://ieeexplore.ieee.org/document/1326587
- Hirakawa, K., Parks, T.W. *Adaptive homogeneity-directed demosaicing
  algorithm.* IEEE Trans. Image Processing 14(3), 2005.
  https://ieeexplore.ieee.org/document/1395991
- Zhang, L., Wu, X. *Color demosaicking via directional linear minimum
  mean-square-error estimation.* IEEE Trans. Image Processing 14(12), 2005.
  https://ieeexplore.ieee.org/document/1532316
- RawTherapee RawPedia — Demosaicing (AHD, AMaZE, DCB, DHT, VNG4, PPG notes).
  https://rawpedia.rawtherapee.com/Demosaicing
- LibRaw / rawpy demosaic enumeration and `postprocess` documentation.
  https://letmaik.github.io/rawpy/api/enums.html
  https://www.libraw.org/docs/API-datastruct-eng.html

## How the main methods work

All Bayer demosaicing reconstructs the two missing colour channels per pixel
from neighbouring samples of a 2×2 CFA tile (`RGGB` on the D5600). The classic
family:

- **Bilinear** interpolates each channel independently — fast, strong colour
  fringing and zipper artefacts on edges.
- **Malvar (AHD's linear precursor)** uses a 5×5 gradient-corrected linear filter
  to interpolate green and then colour differences.
- **AHD** (Hirakawa & Parks) computes horizontal and vertical green
  interpolations (Hamilton–Adams style), measures directional homogeneity in a
  colour-difference space, and blends the two estimates per pixel; high quality
  and moderate cost.
- **DHT** (Zhang & Wu) does directional LMMSE estimation of colour differences
  over a 5×5 window, giving sharper reconstruction at higher cost.
- **PPG** (Gunturk et al.) projects the image onto a smoothness prior — very
  fast, slightly noisier chroma on high-frequency texture.
- **DCB** (Mikhaylov) is an iterative edge-directed, colour-difference-based
  method; excellent fine detail/false-colour suppression, highest cost here.
- **VNG / AAHD** trade artefacts for speed or sharpness.

## Benchmark — Nikon D5600, 24 MP, full decoding

Reproducible tool: `python tools/bench_demosaic.py --nef C:/D5600/DSC_3538.NEF --demosaic ahd,dcb,dht,ppg,aahd,vng`
(full-resolution decode through `rawio.load_image` with camera WB +
`HighlightMode.Reconstruct(3)`; metrics on linear RGB, camera JPEG luminance
correlation resized to the frame):

| Algorithm | Decode time | lap_var | chroma_hp | grad_corr | luma_corr | Visual notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AHD | 2.51 s | 0.1192 | 0.0473 | 0.2477 | 0.7350 | balanced, some false colour on PCB traces |
| **DCB** | **6.68 s** | 0.1010 | 0.0531 | **0.2493** | **0.7377** | **cleanest fine detail / least false colour (100 % visual check)** |
| DHT | 2.63 s | 0.1462 | 0.0626 | 0.2423 | 0.7321 | sharpest detail proxy, more chroma noise |
| PPG | **2.10 s** | 0.1148 | 0.0496 | 0.2474 | 0.7350 | fastest, close to AHD |
| AAHD | 9.42 s | 0.1383 | 0.0507 | 0.2454 | 0.7348 | slow, harsh/oversharpened look |
| VNG | 5.72 s | 0.1216 | 0.0489 | 0.2509 | 0.7378 | slow, artefacts in earlier crop visual check |

`lap_var` = Laplacian variance (detail energy); `chroma_hp` = high-pass chroma
energy proxy; `grad_corr` / `luma_corr` = structure correlation against the
camera's embedded JPEG luminance.  Earlier crop numbers (720×480 PCB region)
gave the same visual ranking; scalar proxies are mixed on DCB because it
trades Laplacian energy for cleaner colour and edges.  Visual comparison of
AHD vs DCB at 100 % zoom confirmed DCB has fewer red/green/yellow fringes,
fewer zipper artefacts and more continuous fine traces.

### Algorithms exposed by rawpy

`rawpy 0.28` exposes `LINEAR, VNG, PPG, AHD, DCB, MODIFIED_AHD, AFD, VCD,
VCD_MODIFIED_AHD, LMMSE, AMAZE, DHT, AAHD`; `DemosaicAlgorithm.isSupported`
reports which are compiled in.  This build supports LINEAR, VNG, PPG, AHD,
DCB, DHT, AAHD; the GPL-pack algorithms (MODIFIED_AHD, AFD, VCD, VCD_MODIFIED_AHD,
LMMSE, AMAZE) are not compiled into the prebuilt wheel and are not offered in
the UI.  `rawio.resolve_demosaic()` raises a clear `LoadError` if a requested
algorithm is unavailable on another build.

## Decision

- **Keep AHD as the default** for interactive preview/develop decoding:
  balanced quality and speed; DCB costs ~2.4–2.7× AHD decode time and decode
  dominates time-to-preview.
- **DCB (and every other supported algorithm) is now a selectable Export
  option** — user-controlled quality/speed tradeoff:
  * Export / Save As dialog → **"RAW demosaic"** combo (Default, AHD, DCB,
    DHT, PPG, AAHD, VNG, Linear), persisted in `export_demosaic` QSettings and
    included in Export Presets.
  * API: `rawio.load_image(..., demosaic="dcb")`,
    `export.render_full(..., demosaic=...)`,
    `export.export_image(..., demosaic=...)`; job dicts pass `"demosaic"`
    through `BatchExportWorker`.
  * `"default"` keeps the existing fast path: LibRaw `half_size` decode for
    resized exports (skips demosaicing), rawpy AHD at full resolution.
  * **Any explicit algorithm** (`ahd`, `dcb`, …) disables the `half_size` skip
    so the chosen demosaic is actually executed at full resolution before any
    resize (`rawio._load_raw`).  LibRaw ignores the demosaic choice in
    half-size mode (AHD and DCB give pixel-identical half-size output), which
    would silently defeat the option.
  * Invalid/unknown keys fall back to `"default"`.
  * Batch export worker count is memory-capped (`_auto_export_workers`) so
    concurrent full-res exports cannot OOM low-memory machines.

### Measured export cost (DSC_3497.NEF, JPEG q92, default develop)

| Export | Default | Explicit AHD | DCB |
| --- | ---: | ---: | ---: |
| Full resolution (6016×4016) | 5.98 s | — | **9.61 s** (+3.6 s) |
| Resized 2048 px long edge | **1.27 s** | 2.39 s | **6.23 s** |

### Tests

`tests/test_improvements.py::test_raw_demosaic_export_option` verifies mapping,
worker plumbing, DCB-vs-default decode differences and a valid DCB export;
`tests/test_ui.py::test_export_dialog_and_prefs` verifies the dialog combo and
`values()["demosaic"]`.

### Backlog

- AMaZE / GPL-pack algorithms require rebuilding LibRaw/rawpy with GPL packs.
- A "Quality preview" toggle for Develop (currently export-only) is deferred;
  preview stays on the fast AHD/half-size path.
- No custom demosaicing implementation was written: LibRaw's implementations
  are mature and licence-compatible; effort is better spent on stages after
  demosaicing.
