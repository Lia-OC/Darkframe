# R&D pass 5 — Full QC audit and hardening

Date: 2026-12-23.  Scope: whole-repository quality control after the pass-4 GPU
and Auto-Edit work: correctness of the CPU/GPU engines, model/sidecar
robustness, export safety, UI persistence, Auto-Edit scene/geometry quality, and
regression coverage.  Nothing in this build is published online.

## Method

- Five read-only QA subagents audited (1) Auto-Edit analysis and proposals,
  (2) CPU engine + I/O, (3) GPU performance/safety + packaging, (4) UI/UX/themes
  and persistence, (5) image quality/tests/docs, writing evidence JSONs under
  the local scratch `qa_quality/` and `qa_autoedit/` folders.
- Every reported issue was re-checked against the real code before patching;
  suggestions that did not reproduce (for example the claim that
  `luma_usm`'s threshold was ignored — verified with threshold 200 giving
  1.3e-5 mean change vs 8.3e-3 at threshold 0) were left alone.
- Regression tests were added for each adopted fix.  Non-UI suites:
  `tests/test_engine.py tests/test_color.py tests/test_improvements.py
  tests/test_no_network.py` → **94 passed** (CPU, GPU off).

## Auto-Edit detection and geometry

| Issue found in QA | Fix |
| --- | --- |
| Warm sandstone/desert landscapes with blue sky were classified as hardware/macro because edge density was high enough to pass the old `hardware_evidence < 0.80` gate. | A landscape cue now vetoes hardware evidence unless *all* PCB-like checks are overwhelming (`edge_density >= 0.115`, `line_density >= 110`, `dense_blocks >= 0.65`, `long_lines >= 20`). FiveK `a0001` now classifies as **landscape** (EV −0.42, no false hardware). |
| A bright card on a dark desk was rejected after adding the full-frame `p50 >= 0.20` content gate. | Card content is judged from the detected card ROI median when a frame is found; a large bright card (`card_area >= 0.15`) is accepted even when text-density heuristics miss blocky synthetic bars. |
| Auto-crop after keystone/straighten used the pre-warp bbox and could cut the card; mapping a bbox through the warp was too loose because the rectangle includes background corners. | `_detect_card_and_text` now also returns the normalized contour quad; `_map_card_crop_through_warp` warps that polygon mask and pads a tight 1.5 % around the transformed card. Synthetic +45° keystone crop now contains the whole warped card and stays inside the expected ROI; real card crops no longer cut edges. |
| Auto-Edit pushed EV on dark hardware shots whose highlights were already near clipping, raising clipped pixels from 1.9 % to 4.8 % (DSC_3471). | Positive EV is capped by existing clip fraction: `clip_hi >= 1 % → ≤0.05 EV`, `>= 1.5 % → 0 EV`; the low-light lift allowance only applies when `clip_hi < 1 %`. DSC_3471 now receives 0 EV, DSC_3108 keeps its +0.28 EV (base clip 0.4 %). |
| High-key scenes could get a black-point stretch that crushes pale tones. | Levels black/white stretch is skipped when `p01 >= 0.30` (except card/document text scenes). |
| Resolution-dependent classification (720 vs 1200/1400) was reported on D5600 frames. | All metrics are computed on the canonical 720 px analysis downsample; the D5600 hardware/card regression (embedded 720 px thumbs) passes for DSC_3108/3113/3471/3538/3540/3606. |
| Synthetic tilt sign / crop geometry claim. | Re-verified: +3° card → detected −3.01°, proposed straighten −3.01°, residual 0.00°; keystone +45° synthetic now crops the transformed card completely. |

## Engine / GPU correctness

- **GPU `camera_look_tone`**: removed per-chunk host syncs (`float(max())` calls)
  and fixed headroom fabrication: pixels with `luma <= 1.0` inside a block that
  also contains clipped pixels now get **exact zero** headroom instead of
  `0.9 × LUT_ratio − 1`.  CPU and GPU now agree to 2.4e-7 (max) and headroom to
  0.0 on a random mixed-range frame; the new regression test checks midtone
  headroom is zero.
- **GPU `box_filter`**: the first separable rewrite had a prefix-sum off-by-one
  and crashed clarity/guided-filter on non-square images (`1599 vs 1600`).
  Fixed with leading zeros; matches `cv2.boxFilter(..., BORDER_REFLECT)` to
  5e-6 max / 5e-7 mean while keeping O(1) per pixel and avoiding the float32
  summed-area loss on 6 MP frames.
- **GPU `linear_to_srgb_extended`** now indexes the same 16 384-entry LUT as the
  CPU encoder (removes redundant `cp.power` calls).
- **GPU lens lateral CA** uses a new `remap_plane_bilinear` kernel matching
  OpenCV `INTER_LINEAR`; full lens parity (distortion + CA + vignette +
  axial CA) on a 1200 px frame: **1.8e-6 max, 9.4e-8 mean** (previously ~0.03
  max on CA paths).
- **GPU bicubic resize** now uses pixel-centre coordinates (matching
  `cv2.resize`); **white-balance matrix** writes into chunked output buffers to
  lower peak VRAM; headroom stays lazy.
- **GPU concurrency / memory**: renders are serialized with a module-level
  `RLock` (CuPy default stream + multi-GB frames).  After success the pool is
  trimmed only when >768 MB cached or <640 MB device-free (keeping warm preview
  speed); after failure all cached blocks are freed.  Two consecutive failures
  trigger a 30 s CPU cooldown so edits don't retry a broken kernel every time.
  GPU fallback clears the stage cache so CPU output never mixes GPU-written
  checkpoints.  1600 px preview: **5–9 ms GPU internal (7 ms wall warm)**.
- **CPU chroma NR**: Gaussian chroma sigma is capped at 3 px at full resolution
  (the old `radius_scale=1` path reached 9.5 px and smeared colour edges).
- **Stage cache**: UI-only keys (`cp_colour_gate`, `brush_radius`, `*_ui`) are
  stripped from stage-key payloads, and gray-point geometry keys use the same
  helper.
- **`pipeline.output_size`** now uses `ops._crop_after_rotation`, so the reported
  output size matches actual rotated/cropped pixel rounding; CPU `develop` now
  fills `info['elapsed_ms']` like the GPU path.

## Model / sidecar robustness

- **`normalize()`** now validates the incoming tree recursively against the
  default schema: wrong-typed sections (`enabled: []`, `white_balance: "camera"`,
  `grading: null`), non-numeric scalars (`ev: null`), NaN/inf values, malformed
  curves (`[[255, "a"]]`), bad LCH band lists, unknown blender bands, invalid
  crop/aspect values, malformed spots/control points and non-dict red-eye regions
  all fall back safely instead of crashing `develop`.  Valid trees round-trip
  unchanged (types preserved).  Legacy `retouch.red_eye` merges field-wise with
  `portrait.red_eye` and sets `version = 2`.
- `retouch.cp_colour_gate` is now part of the default tree (UI-only key).
- **XMP sidecars**: ElementTree already decodes XML entities; the extra
  `_unescape()` on parsed Adjustments/Snapshots/GPS text was removed.  Titles
  like `Rock & Roll <Live> "2024"` and keywords `a&b`, `<tag>` round-trip
  exactly (new test).
- Service caches: deleting/evicting a file also drops its dust reference cache;
  full-res dust references are only retained under the commit-memory guard.
- Editor `_apply_color_blender` skips non-dict mixer values defensively.

## Export / I/O safety

- Export **refuses to overwrite the source image** (same normalized path),
  including through `conflict="rename"` or `"skip"`.
- Writes go to a sibling temp file (`.<name>.<pid>.<tid>.tmp`) and are
  atomically `os.replace`d on success; render/encode failures remove the temp
  file and leave the previous destination intact.  `conflict="skip"` now returns
  `None` instead of claiming the path was written.
- Export parameters are clamped (`quality 1..100`, `dpi 72..1200`, `bit_depth`
  8/16, valid subsampling/conflict/demosaic/output-sharpen values), so stale
  QSettings or hand-edited presets cannot produce corrupt files.
- Suffixes/templates cannot double the extension (`suffix=".jpg"` or a template
  ending in `.jpg` no longer yields `name.jpg.jpg`).
- **JPEG preview decode** now uses a Pillow `draft()` target on the long edge
  only, then downsamples 8-bit previews before ICC/EOTF; 16-bit PNG/Pillow `I`
  inputs are always scaled by 65535 (fixes the dark 16-bit fallback).  A
  6000×4000 JPEG loads at 1600 px in ~0.5 s on the loaded test host.
- Export persistence now round-trips suffix, template and apply-adjustments.
- Close waits up to 8 s for cancel of export/batch-auto/print/merge workers
  (previously 3 s, which could destroy a still-running QThread on large jobs).

## UI

- Thumbnail queue bounded (`len(_pending) >= 64` skips new prefetch requests);
  filmstrip prefetch now estimates visible rows from the viewport instead of a
  fixed 24-row burst, so off-screen rows cannot starve on-screen thumbs.
- GPU status label order verified (`available && enabled → device`; disabled vs
  CPU fallback); preferences toggle tests pass.

## Verified not reproducible / left unchanged

- `luma_usm` threshold: works (threshold 200 gives 1.3e-5 mean change vs 8.3e-3 at threshold 0); no change.
- Synthetic straighten direction: round-trips to 0.00°; no change.

## Qt offscreen test crash (fixed)

`tests/test_ui.py` crashed intermittently with an access violation inside
`QApplication.processEvents()` after several windows had been created in one
process.  Root cause: the preview worker (`rawio._load_raw`) and the four
thumbnail worker threads (`extract_embedded_thumb`) entered rawpy/LibRaw
concurrently (the earlier `_RAWPY_LOCK` had been lost in a refactor);
concurrent `raw.camera_whitebalance` access produced the crash.  All rawpy
handles now open and postprocess through `rawio._rawpy_open` under a module
`RLock`, and `closeEvent` stops every window timer (`undo/autosave/slideshow/
full-res`) before tearing down pools and the catalog.

Two consecutive full runs of `tests/test_ui.py` now pass (32 passed each), and
the non-UI suites pass 94 tests.

## Frozen exe GPU probe (fixed)

The freshly rebuilt `dist/Darkframe/Darkframe.exe` bundles CuPy, the
CUDA 12 runtime/NVRTC wheels and the MSVC runtime DLLs; the build script now
walks `cuda.bindings` directly instead of `collect_all('cuda')` (whose import
subprocess could die under host memory pressure and silently omit
`cuda.bindings.cyruntime`).  The frozen app's probe logs
`GPU probe: CUDA ready — NVIDIA GeForce RTX 3070 Laptop GPU` and a scripted
session completes with no GPU fallback warnings, so the packaged build uses the
GPU engine on this machine.

## Test status

- `tests/test_engine.py tests/test_color.py tests/test_improvements.py
  tests/test_no_network.py`: **94 passed** (GPU off).
- `tests/test_ui.py`: **32 passed** (two consecutive full offscreen runs).
- New regression tests: malformed normalize/develop, legacy red-eye merge,
  sidecar XML entity round-trip, camera-look headroom gating, output-size ↔
  actual render, export source protection/atomic temp + skip return, suffix
  double-extension guard.
- Manual stress checks: 25 s concurrent preview + 4-thumbnail worker loop and
  8 repeated window open/crop/close cycles completed without crashes after the
  rawpy lock fix; GPU lens parity 1.8e-6 max; GPU preview warm 5–9 ms.
