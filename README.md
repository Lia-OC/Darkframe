# Darkframe

An open-source, local-only photo browser and RAW developer for Nikon and
other camera files — no account, no login, no upload and no telemetry.

| Library browser | Viewer & before/after | Develop |
| --- | --- | --- |
| ![grid](docs/images/grid.jpg) | ![before/after](docs/images/before-after.jpg) | ![develop](docs/images/develop.jpg) |
| **Crop tool** | **Colour control points** | **Image viewer** |
| ![crop](docs/images/crop-tool.jpg) | ![control points](docs/images/control-points.jpg) | ![viewer](docs/images/viewer.jpg) |
| **Auto-Edit tab** | | |
| ![auto-edit](docs/images/auto-edit.jpg) | | |

```
darkframe/                 the application (Python 3.11, PySide6, rawpy/LibRaw)
  model/                adjustments tree, XMP sidecar I/O, SQLite catalog
  engine/               RAW decode, 13-stage develop pipeline, export, thumbnails
  ui/                   main window, thumbnail grid, viewer, edit palette, dialogs
docs/                   architecture, algorithms, research and QA notes
tools/                  benchmark, parity-check, calibration and Windows build scripts
tests/                  284 tests with qa/sample_images (engine, colour/ICC, improvements incl. optional torch/torch-CPU parity, no-network guard, review regressions, extended ops/IO/model/UI coverage, UI workflows); pure unit tests run without samples
qa/                     QA screenshots + sample images used by tests
```

## What it does

**Library & File Management** — folder browser with favourites, **Albums**, and **Smart Lists**
(saved filters), thumbnail grid **and detailed list view** (`Ctrl+L`), right-click context menu,
sorting by 14 keys, interactive star & colour-swatch filter bar (type / rating / unrated / label /
protected / text including camera, lens & IPTC keywords), **RAW + JPEG pair stacking** (`View ▸ Stack RAW + JPEG Pairs`),
**Burst Sequence Grouping** (`View ▸ Group Burst Sequences`), `Edit ▸ Select` submenu (RAW / JPEG / Rated / Unrated / Protected / Invert),
safe local file management preserving paired `.xmp` sidecars (**Cut / Copy / Paste**, **Move / Copy to Folder**, **Rename (`F2`)**,
**Batch Rename** with live preview, **Delete to Recycle Bin (`Del`)** refusing protected images, **Reveal in Explorer**),
offline **WAV Voice Memo** badge & playback, batch 0–5 star ratings, 9 colour labels, protection flags,
**IPTC / XMP metadata & GPS location editing** (with IPTC presets and **Offline GPX Track Log Auto-Geotagging**)
stored in XMP sidecars that other editors can read (`mdat:rating`, `mdat:label`, standard `xmp:Rating`,
`dc:*`, `photoshop:*`, `exif:GPS*`).

**Viewer** — dark matte workspace with crisp vector toolbar icons, quick rating/label bottom strip,
fit / **fit short edge (`Ctrl+2`)** / 13 %–400 % zoom dropdown, pan, **Navigator mini-map**,
filmstrip with live thumbnails (horizontal under the viewer or vertical on the right, `F` toggles), before-and-after
split view with draggable handle, rule-of-thirds grid, **AF focus point display (`K`)**, clipped highlight/shadow overlays
with clickable histogram warning triangles, live cursor pixel `(x, y) R/G/B` readout, RGB / R/G/B-split / brightness histogram,
fullscreen, configurable **Slideshow Options** (timing, loop, EXIF overlay HUD, voice memo autoplay),
**2-up / 4-up compare viewers with synchronized zoom & pan** (`View ▸ 2-Image / 4-Image Compare`),
rich EXIF + camera MakerNote metadata panel.

**Workspace, Layouts & Themes** — 14 built-in themes (dark: Studio Dark, AMOLED, Midnight Slate,
Warm Darkroom, High Contrast Dark, Graphite Pro, Nord Frost, Forest Dark, Plum Studio, Teal Ocean;
light: Light Studio, Solarized Light, Warm Paper, High Contrast Light), plus an offline custom theme
builder with live preview; theme swatches in the menu and `Ctrl+Alt+T` to cycle themes.
Six workspace layout presets (`Ctrl+Alt+1–6`): Develop, Library / Browse, Cull / Light Table,
Edit Focus, Compare and Minimal / Presentation. Custom layouts can be saved/deleted from
`Window ▸ Workspace Layouts`; the active layout, panel visibility, dock widths, window geometry,
thumbnail size and filmstrip state persist across restarts. Utility bar visibility is toggleable.

**Develop** (non-destructive, saved per image in the sidecar, with amber modified-section indicators, per-section Reset and **Adjustment Presets** bar):

| Group | Adjustments |
| --- | --- |
| Exposure | Exposure compensation ±5 EV (1/6 EV steps) with highlight headroom recovery (>1.0) |
| White balance | camera / auto / natural-light auto / incandescent / 6 fluorescent + 5 high-CRI fluorescent lamp presets / sunlight / cloudy / shade / flash / underwater / sodium-vapour / colour temperature 2500–10000 K / linear-light gray-point sample; fine temperature & tint |
| Picture Control | All **32 Picture Controls**: Standard (Camera compatible, Auto, Standard, Neutral, Vivid, Portrait, **Rich Tone Portrait**, Landscape, Flat), Monochrome (Monochrome, **Deep Tone Monochrome**, **Flat Monochrome**), and all **20 Creative Picture Controls** (Dream, Morning, Pop, Sunday, Somber, Dramatic, Silence, Bleached, Melancholic, Pure, Denim, Toy, Sepia, Blue, Red, Pink, Charcoal, Graphite, Binary, Carbon); Effect Level (0–100%), quick adjust, contrast, brightness, saturation, hue, clarity, sharpening, mid-range sharpening, quick sharp (positive & negative softening), signed highlights & shadows with RAW headroom recovery, white/black level; custom tone curve with histogram backdrop; monochrome colour filter effects (None/Yellow/Orange/Red/Green applied before B&W conversion) & 10 tonings; 8-band colour blender; 3-way colour grading with balance/blending; Color Mode I / II / III |
| Active D-Lighting | Off, Low, Normal, High, Extra High 1/2, Auto |
| Color Booster | 0–100, Nature / People |
| Camera & lens | focal-length-aware auto distortion (on/underwater), manual distortion, lateral & axial CA, vignette, fisheye, PF flare, diffraction compensation |
| Composition | aspect-ratio-locked interactive crop tool (19 presets + Custom W:H + Swap Orientation + live pixel dimensions), straighten + **interactive Horizon tool (`R`)**, true 2D keystone perspective H/V, **Include Areas with No Image Data** toggle (largest inscribed auto-crop when off), rotate 90° CW/CCW / 180° |
| Levels & Curves | RGB/R/G/B point curves with live channel histogram backdrop, **Auto Contrast**, **Black / Neutral Gray / White point pipettes**, input/output levels, gamma |
| LCH | Master Lightness, **Color Lightness**, Chroma, and Hue curves for 9 colour ranges (with 60°/120°/180° hue range selector & rainbow midline), exclude gray |
| Light & Color | brightness, contrast, highlight protection (with >1.0 RAW headroom recovery), shadow protection, D-Lighting HS, saturation |
| Sharpness | Sharpening or Unsharp Mask (intensity, radius, threshold, **RGB / R / G / B / C / M / Y channel weights**) |
| Noise Reduction | 4 distinct classical methods (Camera's NR / Faster / Better Quality / Better Quality 2013 NLM), luminance, colour, sharpness, edge, standalone astro hot-pixel NR, colour-moiré reduction; **Auto-Edit AI Denoise**: on/off toggle with **NAFNet width-32 (MIT)** or **NIND UNet (GPL-3.0)** selection, local ONNX inference at 50 % blend |
| Portrait | skin softening, portrait impression balance (brightness/hue), auto red-eye |
| Touch-up | Local colour control points (colour similarity gate, **Show Affected Area** live selection mask, per-point enable/reset, size, brightness, contrast, saturation, hue, warmth), retouch brush / dust-spot removal, reference-frame image dust-off, red-eye pick |
| Multi-Frame Merge | **Noise Reduction Stack**, **2× Super-Resolution**, and **Mertens HDR Exposure Fusion** outputting 16-bit LZW TIFF with ICC + EXIF + GPS |

**Output** — export/save as JPEG (quality 1–100, 4:4:4 / 4:2:2 / 4:2:0 subsampling), **WebP** (quality 1–100),
TIFF 8/16-bit (LZW / ZIP / uncompressed), PNG 8/16-bit (full Unicode path support); resize by long edge / short edge / percent / W×H pixels
(with keep-aspect); **Output Sharpening** (None / Screen / Print); configurable DPI; batch export with
progress, **Export Presets**, **Date Subfolder Hierarchy**, and **File Conflict Policy** (rename / overwrite / skip);
colour space **sRGB / Adobe RGB (1998) / Display P3 / ProPhoto RGB** with embedded ICC v2 profiles;
full **EXIF, GPS SubIFD & IPTC/XMP metadata embedding** across JPEG, WebP, PNG, and TIFF; filename suffix or template tokens
(`{name} {date} {year} {month} {day} {camera} {lens} {iso} {rating} {seq}`);
**Print…** (`Ctrl+P`: Fit to Page, Actual Size PPI, Full-res render, Margins, Captions, and **Contact Sheet** with live page preview);
**Export Photo Info** (CSV / tab-separated metadata list); adjustment presets, **Copy All / Copy Modified /
Paste Selected Adjustments**, undo/redo (`Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z`), and **Named Snapshots** in the Versions tab.

**RAW** — NEF/NRW and 20+ other RAW formats through LibRaw (camera white
balance, linear decode, per-camera daylight WB, full SubIFD dimensions, camera MakerNote lens/AF/PC/ADL parsing)
plus full 16-bit RGB TIFF & PNG loading, with a calibrated camera-look tone curve matching D5600 in-camera
JPEG previews within ~0.01 mean luminance.
**High Efficiency (HE) and HE*** NEFs (intoPIX TicoRAW/JPEG XS,
compression codes 13/14) are decoded through the optional local `ticoraw`
CLI to a cached DNG before the normal LibRaw pipeline; standard Lossless
Compressed NEFs (code 3) load directly in LibRaw. If `ticoraw` is not
installed, HE/HE\* opens with a clear install hint instead of a generic
LibRaw error. The optional `ticoraw` decoder path and the CC0 Z8 test samples are
documented in `docs/research/rd-pass-7.md`.
Clipped highlights are reconstructed during decode (LibRaw `Reconstruct(3)` with
WB-scale restoration) and rolled off through a C¹ highlight shoulder; Picture Control
and Light & Color highlight recovery still reclaim the RAW headroom. Detail processing
uses luma-channel noise reduction and luminance-only unsharp masking to avoid colour
blotches/fringes. Export / Save As offers a **RAW demosaic** choice (Default fast decode,
AHD, DCB for maximum fine detail at ~3× decode time, DHT, PPG, AAHD, VNG, Linear) with
full-resolution demosaicing for explicit picks. The research, benchmarks and design notes
behind these changes are in
[`docs/research/`](docs/research/README.md).

**GPU acceleration (optional, NVIDIA CUDA + AMD/Intel/Apple PyTorch)** — the
13-stage develop pipeline keeps the frame in VRAM, falls back per stage to CPU
for tools without a portable kernel, and transparently re-renders the whole
frame on CPU if a GPU kernel fails or VRAM/commit runs out. NVIDIA GPUs use
CuPy/CUDA for lowest launch overhead (~0.2 s default / ~0.7 s heavy on a 24 MP
D5600 frame vs ~2.4 s / ~8 s CPU; 1600 px previews 7–21 ms on the RTX 3070
test machine). AMD (ROCm/HIP on Linux, DirectML on Windows), Intel (XPU or
DirectML) and Apple Silicon (MPS) use the optional PyTorch backend, which runs
the same stage code through a CuPy-compatible tensor layer
(`darkframe/engine/torch_compat.py`) and is validated against the CPU engine on a
PyTorch-CPU parity run. Pick **GPU acceleration** or **CPU only** directly in
the top-level **Options** menu (also mirrored as radio buttons in
**Options ▸ Options… ▸ Graphics Acceleration**, which shows device/backend/VRAM
status); the status bar shows a `GPU`/`CPU` pill
with its tooltip naming the vendor backend and per-frame timing. `DARKFRAME_GPU=0`
forces CPU; `DARKFRAME_GPU_BACKEND=cupy|torch` and `DARKFRAME_TORCH_DEVICE=xpu|cuda|dml|mps|cpu`
allow explicit selection. GPU packages are optional at install time and nothing
is sent off the machine. See
[`docs/research/gpu-acceleration.md`](docs/research/gpu-acceleration.md) and
[`docs/research/rd-pass-6.md`](docs/research/rd-pass-6.md).

**Default original view & Auto-Edit tab** — opening or previewing an image with no saved adjustments never applies edits: RAW files show the selected file's own embedded camera preview (full-resolution 1:1 on zoom), and raster files display unchanged. Previously saved non-default sidecar edits are still loaded and rendered as before. The develop pipeline and adjustments run only after you change a control manually. All automatic-editing tools live in the dedicated **Auto-Edit** right-dock tab under the **Auto-Edit (Smart Enhance)** section (Scene Mode, Strength, **AI Denoise on/off + NAFNet width-32 / NIND UNet model selector**, auto-straighten/crop, Analyze, Auto-Edit, Batch Auto-Edit) and nothing runs automatically on load or preview. **Strength defaults to 60%** for a natural starting point (double-click resets to 60%; 100% applies the full recipe).

**AI Denoise (Auto-Edit)** — an optional **AI Denoise** checkbox in **Auto-Edit (Smart Enhance)** with two individually selectable local neural models: **NAFNet width-32 (MIT)** and **NIND UNet (GPL-3.0)** (both credited in **About** and `THIRD_PARTY_NOTICES.md`). When enabled and Auto-Edit detects noise, it proposes `noise_reduction.ai_model` with a 50 % blend of model output and original pixels (scaled by the Auto-Edit Strength slider); the classical luminance/colour/edge values are retained as an automatic fallback if the model or runtime is unavailable. Inference is fully offline — bundled ONNX models run through ONNX Runtime with DirectML on Windows (CUDA if present, CPU fallback) or OpenCV DNN CPU; no downloads or network calls. Selection persists in settings, works with Batch Auto-Edit, and is stored non-destructively in the XMP sidecar. Benchmarks and model/credit details: [`docs/research/neural-denoising.md`](docs/research/neural-denoising.md), `darkframe/assets/models/MODELS.md`.

**Undo Auto-Edit** — a dedicated **Undo Auto-Edit** button in the Auto-Edit (Smart Enhance) section appears below Batch Auto-Edit. It is enabled while the current image still matches an applied Auto-Edit result (including after closing and reopening the app, because the undo record is persisted). Clicking it restores the exact adjustments from before Auto-Edit; if Auto-Edit created the XMP sidecar it is removed completely, and if a sidecar/rating/label/manual edits existed beforehand the previous sidecar and adjustments are restored. Manual adjustments after Auto-Edit disable the button (use Undo/Ctrl+Z for those steps). Works for single and batch Auto-Edit results; the panel confirms whether the sidecar was removed or the previous state restored.

**Auto-Edit research improvements (pass 15)** — Auto Levels now restores contrast on genuinely low-contrast/hazy frames using a 0.2 % black/white tail clipping budget, a bounded 1.30× range expansion and gamma compensation that keeps the median steady (inspired by RawTherapee/darktable Auto Levels and AutoLevels low-contrast handling), with modest contrast/saturation coupling. Backlit/high-DR frames get targeted **Shadow Lift** based on the backlit score (with black-point cleanup skipped so it cannot cancel the fill) while Highlight Protection keeps bright areas from clipping. White balance keeps its Shades-of-Gray + neutral-patch estimator and adds a first-order **Gray-Edge** cross-check that damps strong casts when the estimators disagree. A slightly wider 0.11 EV deadband and 0.42 targets for naturally lit scenes keep exposure stable. Details and sources: [`docs/research/rd-pass-15.md`](docs/research/rd-pass-15.md).

**Auto-Edit research improvements (pass 16)** — a four-unit audit on 62 local files (D5600 NEFs, Nikon transfers, HE previews, QA samples, Canon CR3) fixed the pass-15 Auto Levels headroom bugs: per-channel clipping from a luma-tail window (max-channel p95/p99.8 guard now enforces the 0.2 % budget), the high-key window-clamp bug (effective 1.82× gain → exact 1.30×), median drift from uncompensated black-point cleanup, and backlit black-point interference. Scene classification was hardened (62/62 labels at both 900 and 1200 px), exposure now meters a backlit subject ROI with a predicted max-channel clip budget, highlight protection uses true luma clipping plus post-Levels headroom, low-key outdoor frames keep their shadows, and single/batch workers share one developed 1200 px baseline (so their proposals are identical; card-crop geometry is no longer double-warped). Strength 0 preserves manual tonal edits, and 24 MP analysis no longer makes a full-frame clipped copy. Details and measurements: [`docs/research/rd-pass-16.md`](docs/research/rd-pass-16.md).

**Auto-Edit exposure protection** — Auto-Edit preserves a well-balanced exposure instead of pushing every frame to a bright mid-grey. It uses a deadband plus a highlight-headroom cap on positive EV (derived from p95/p99 and clipped-highlight fraction), keeps low-light/night scenes dark, does **not** stack Active D-Lighting, applies only gentle black-point cleanup (never a forced white-point stretch), and softens contrast/clarity on high-key frames with Highlight Protection. This prevents the over-bright/blown-out look seen with the earlier recipe while retaining the scene-aware WB, clarity, text USM, NR and geometry fixes — see [`docs/research/rd-pass-13.md`](docs/research/rd-pass-13.md).

**Auto-Edit scene intelligence (manual, in the Auto-Edit tab)** — analyzes the rendered image for exposure,
white balance cast, noise/sharpness, skin coherence, sky/foliage, card/document
geometry and text density, and **electronics / hardware/pcb/motherboard fine
structure** (edge density, dense blocks, long straight edges, dark metal and
colour accents) so product/motherboard shots get macro-product clarity and
sharpening instead of being mistaken for portraits or cards. Warm textured
landscapes (e.g. sandstone desert with blue sky) are protected from false
skin/card matches via skin-texture smoothness and paper/hardware gates.
Outdoor photography is classified with HSV sky/vegetation cues: the
**Landscape / Outdoor / Nature** mode covers foliage, lawns, parks, woodland,
autumn trees and open-sky vistas without needing a big blue sky band, and the
**Outdoor / Urban** mode handles city/plaza/architecture scenes with sky and
trees. Both veto the hardware detector — dense hedge/leaf texture and city
roofs are no longer mistaken for PCBs — and are regression-tested on a local
corpus of CC0 Z 8/Z 9/Z 6III/Z f/Z5 II/Z50 II HE/HE* NEF samples plus
D5600 NEFs and MIT-Adobe FiveK DNGs. Low-light auto-edits are deliberately
restrained (target median 0.28, EV cap +0.50, no stacked ADL/shadow lift) and
hardware/motherboard shots keep as-shot white balance and gain no saturation
boost, with gentle clarity/sharpening and protected blacks — see
[`docs/research/rd-pass-4.md`](docs/research/rd-pass-4.md),
[`docs/research/rd-pass-7.md`](docs/research/rd-pass-7.md) and
[`docs/research/rd-pass-8.md`](docs/research/rd-pass-8.md). Pass 9's whole-code
QC sweep fixes TIFF Exif/GPS sub-IFD round-tripping, 16-bit grayscale+alpha TIFF
loading, no-EXIF GPX matching, sidecar source-of-truth in batch Auto-Edit,
corrupt QSettings/theme/preset handling and widget/preview input guards — see
[`docs/research/rd-pass-9.md`](docs/research/rd-pass-9.md). Pass 10 adds
corrupt SQLite catalog auto-quarantine & recovery, sidecar-as-truth metadata
syncing, PyTorch GPU backend flip/device-rebind/blur fixes, thread-safe GPU
state, sidecar-first per-file read-only error handling across UI batch metadata
slots, orphan sidecar/voice-memo collision safety in file operations, and full
corrupt-input hardening across `ops.py`, `merge.py`, viewer/compare, and edit
widgets — see [`docs/research/rd-pass-10.md`](docs/research/rd-pass-10.md). A
follow-up QC pass (pass 11) adds sidecar GPS altitude bounds, GPX/EXIF
datetime boundary guards, export parameter/template/suffix hardening, catalog
cache clearing, shared sidecar/WAV deletion safety, malformed EXIF/EXIF-writer
sanitising and printing/thumbnail/lens-profile guards — see
[`docs/research/rd-pass-11.md`](docs/research/rd-pass-11.md). Pass 12 moves all
Auto-Edit (Smart Enhance) controls into their own right-dock tab and makes the
default viewer show the original file preview with no automatic edits — see
[`docs/research/rd-pass-12.md`](docs/research/rd-pass-12.md).

**QC hardening (pass 5)** — malformed sidecars/presets now normalize safely
against the schema; export refuses to overwrite the source and writes atomically
through a temp file (with clamped quality/DPI/bit-depth and no double
extensions); JPEG previews decode through a fast draft path; 16-bit PNG/Pillow
inputs are no longer darkened; Auto-Edit card crops follow the keystone/straighten
warp as a tight polygon and positive EV is capped when highlights already clip;
GPU lens CA/resize/sRGB/tone kernels match CPU to ≤2e-6, with serialized renders,
pool trimming and a failure cooldown. See
[`docs/research/rd-pass-5.md`](docs/research/rd-pass-5.md).

## Deliberately not included

Cloud upload and sharing services; update checkers; print-plug-in integrations;
movie editor; camera tethering; third-party binary adjustment presets;
online map tiles.

## Install & run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# optional CUDA GPU engine (no system CUDA toolkit required; CUDA 12 runtime/NVRTC wheels)
uv pip install --python .venv/Scripts/python.exe cupy-cuda12x nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
# optional AMD / Intel / Apple GPU engine via PyTorch (pick the wheel for your GPU/runtime):
#   AMD Linux (ROCm):      uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
#   Intel Arc (XPU):       install the Intel/PyTorch XPU wheel (or torch-directml on Windows)
#   AMD/Intel Windows:     uv pip install torch-directml
#   Apple Silicon (MPS):   standard macOS arm64 PyTorch wheel
# optional neural denoise runtime (bundled in frozen Windows builds):
#   uv pip install --python .venv/Scripts/python.exe onnxruntime-directml
#   (models are bundled under darkframe/assets/models; without ONNX Runtime
#    the app falls back to OpenCV DNN CPU or classical noise reduction)
# optional HE/HE* NEF decoder (TicoRAW → cached DNG; Rust toolchain required)
cargo install --locked ticoraw-cli
.venv/Scripts/python.exe -m darkframe.app
# optional: open a folder directly / run the scripted QA session
.venv/Scripts/python.exe -m darkframe.app --folder "C:/path/to/photos"
```

## Tests

```bash
QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe -m pytest -q
# 284 tests with sample corpus; pure unit tests run without samples (GPU parity tests run when a GPU backend is available)
```

## ## Keyboard shortcuts

All action shortcuts are remappable from **Options ▸ Controls / Shortcuts…**
(click a shortcut cell and press the new combination; **Clear Selected**
disables one, **Reset All to Defaults** restores the built-ins). Fixed gestures
(Space + drag pan, `[` / `]` brush size, `Esc` cancel, `+` / `-` viewer zoom) are
listed at the bottom of the dialog. The filmstrip mouse-wheel behaviour is
configurable in **Options ▸ Options…**: advance image on wheel (default; Alt
scrolls the strip) or scroll the strip on wheel (Alt advances the image).

`0`–`5` rating · `Shift+1`–`9`/`0` colour labels · `Ctrl+S` save sidecar · `Ctrl+E` export · `Ctrl+P` print ·
`Ctrl+X`/`C`/`V` cut/copy/paste files · `F2` rename · `Del` Recycle Bin ·
`Ctrl+G` grid · `Ctrl+L` list · `Alt+9` viewer · `Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y`
undo/redo · `Ctrl+Shift+C/V` copy/paste adjustments · `Ctrl+U` revert to original ·
`Ctrl+R` / `Ctrl+Shift+R` rotate 90° CW/CCW · `C` crop · `R` straighten horizon · `J` retouch
brush · `P` colour control point · `T` grey point · `G` grid · `K` focus point · `H` highlights ·
`S` shadows · `F` filmstrip · `Ctrl+B` before/after · `Ctrl+0`/`1`/`2` fit / 100 % / fit short edge · `←/→`
previous/next · `F11` fullscreen · `Esc` cancel tool / stop slideshow.

## Credits & third-party models

- **NAFNet width-32** — Megvii Research (Liangyu Chen, Xiaojie Chu, Xiangyu
  Zhang, Jian Sun), *Simple Baselines for Image Restoration* (ECCV 2022).
  MIT License; weights converted from the darktable-ai model package (SIDD
  training data, MIT). See `darkframe/assets/models/LICENSE-NAFNet.txt`.
- **NIND UNet** — Benoit Brummer (UCLouvain), *Natural Image Noise Dataset*
  (CVPR Workshops 2019). GPL-3.0; ONNX weights from the darktable-ai model
  package. See `darkframe/assets/models/LICENSE-NIND-GPL-3.0.txt`.
- **ONNX Runtime / DirectML** — MIT (Microsoft / Linux Foundation).

Full notices and provenance: `THIRD_PARTY_NOTICES.md` and
`darkframe/assets/models/MODELS.md`.

## Licence

GNU GPL v3 or later (`LICENSE`).  Darkframe is an independent clean-room
implementation and is not affiliated with or endorsed by Nikon Corporation.
It contains no Nikon source code, SDK, firmware or decompiled binaries, and no
proprietary Nikon data is bundled or required.  "Nikon" and "NEF" are
trademarks of Nikon Corporation and are used only to describe compatibility.
".nka" is not used as Darkframe's adjustment-file format (Darkframe uses
`.dfadj.json`/`.json` and only reads legacy `.nka` files if present).
TicoRAW / JPEG XS are technologies of intoPIX SA; Darkframe does not include
proprietary codec code and optionally invokes an independent local `ticoraw`
CLI when the user installs it.  Documentation screenshots are the author's own
sample photographs.  Other trademarks are the property of their respective
owners.
