# R&D Pass 2 — Export Demosaic Choice, Memory Guard, Colour QA & Follow-up Experiments

Second continuous-improvement pass after the initial R&D baseline.
Nothing here was published externally; local commit history holds each step.

## 1. Export RAW demosaic selection (user-controlled quality/speed)

Requested follow-up: make DCB (and the other supported demosaic algorithms)
available as an export option rather than hard-coding AHD everywhere.

**Implemented**

- `rawio.RAW_DEMOSAIC_CHOICES` / `resolve_demosaic()` — Default (fast path),
  AHD, DCB, DHT, PPG, AAHD, VNG, Linear; validates `DemosaicAlgorithm.isSupported`.
- `rawio.load_image(..., demosaic=...)` / `_load_raw(...)`:
  * `"default"` preserves the existing fast path (LibRaw `half_size` for
    resized exports; AHD at full resolution).
  * Any explicit algorithm forces `half_size=False` so LibRaw actually runs
    the requested demosaic; LibRaw ignores the demosaic choice in half-size
    mode (AHD and DCB were pixel-identical there — a silent-failure trap).
  * Unknown keys fall back to default; unsupported algorithms raise LoadError.
- `export.render_full`, `export.export_image`, `_export_image_reserved` accept
  `demosaic=`; `BatchExportWorker` job dicts and `_run_export_job` forward it.
- Export / Save As dialog: **RAW demosaic** combo with tooltip explaining the
  default fast path and DCB cost; persisted in `export_demosaic` QSettings and
  Export Presets; Save As now also persists last-used export settings.
- `tools/bench_demosaic.py` reproduces full-res timings and quality proxies.
- Visual check (100 % PCB crop, AHD vs DCB, vision-assisted): DCB shows fewer
  red/green/yellow fringes, fewer zipper artefacts and more continuous fine
  traces.
- Measured export cost (DSC_3497.NEF, JPEG q92): full-res default 5.98 s vs
  DCB 9.61 s; 2048 px long edge default 1.27 s, explicit AHD 2.39 s, DCB 6.23 s.

**Tests**: `test_raw_demosaic_export_option` (mapping, worker plumbing, actual
DCB-vs-default decode difference, valid file export), UI dialog combo check.

## 2. Batch export memory guard

`BatchExportWorker` now uses `_auto_export_workers()`:
`min(4, cores // 2, max(1, (avail_commit − 1.5 GB) // 1.5 GB))`.
On a healthy machine this is unchanged (up to 4 workers); with ≤4.5 GB free
commit it serialises to 1 worker so a batch of 24 MP RAW exports cannot OOM.
Tested by `test_batch_export_worker_memory_guard`.

## 3. Colour-science QA

`tests/test_color.py` adds:
- CIEDE2000 implementation validated against Sharma, Wu & Dalal (2005)
  reference pairs, plus symmetry/identity/neutral checks.
- ICC conversion agreement with LittleCMS-generated profiles for Adobe RGB
  (1998), Display P3 and ProPhoto RGB: channel max diff ≤ 1.5 code values
  (LCMS 8-bit quantisation), ΔE2000 < 1 for every patch, sRGB round-trip
  error < 0.002, white maps to white.
- White-balance checks: camera mode identity, auto-WB cast reduction with
  perceptual ΔE improvement, temperature slider direction and luminance
  normalisation.

## 4. Follow-up experiments evaluated (with outcomes)

| Experiment | Result | Decision |
| --- | --- | --- |
| End-to-end highlight modes after shoulder (Clip/Blend/Rec3/5/7) | Rec3 vs Rec5/7 differ <0.01 in highlight gradation stats after the shoulder; Rec3 is 1.8–4× faster; camera-JPEG quantile error unchanged | Keep Reconstruct(3) |
| Downsample-proxy NLM (2×) | PSNR −1.5…−3 dB, texture retention 0.50–0.67 | Rejected |
| Dither before 8-bit NLM | Identical metrics, slower; no visible gradient banding either way | Not needed |
| Joint-guided chroma NR | +0.4 dB PSNR, chroma RMSE −4 %, but 2–3× slower | Backlogged as optional quality mode |
| Luminance-adaptive shadow NR blend | +0.2–0.3 dB on signal-dependent noise, no highlight loss; changes slider semantics | Backlogged / optional future feature |
| rawpy GPL-pack algorithms (AMaZE, AFD, LMMSE…) | `isSupported=False` in prebuilt LibRaw wheel | Not available; documented |

## 5. Code review notes

- Ran `pyflakes` across `darkframe/`, `tools/`, `tests/`; the only findings are
  pre-existing unused imports/variables in UI modules and one false-positive
  lambda capture in a benchmark tool (fixed).  `py_compile` / `compileall`
  clean; no bare `except`, no mutable default arguments (AST audit).
- Export format smoke tests: TIFF LZW/ZIP/uncompressed 16-bit and PNG 16-bit
  all write valid files.
- Assessed `PreviewService` caching/threading, `rawio` EXIF orientation and
  raster ICC handling, `icc.py` profile writer, `pipeline.StageCache` keys,
  `export.py` conflict resolution/metadata injection — no additional defects
  found; colour conversion verified against LittleCMS (above).
- Updated README, `docs/ARCHITECTURE.md`, `docs/research/*`,
  `docs/algorithms/export-demosaic.md`,
  `docs/performance/baselines.md`.

## 6. Outstanding opportunities (unchanged or new)

See `docs/research/backlog.md`: neural denoiser evaluation on a real paired
sensor-noise set, float/16-bit NLM, BM3D-class filtering, darktable-style
chroma highlight reconstruction, CIEDE2000 on a real colour chart, GPU preview
path, optional quality-mode colour NR, shadow-weighted NR, and a
"Quality preview" demosaic toggle for Develop.
