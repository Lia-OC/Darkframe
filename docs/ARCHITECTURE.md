# Darkframe architecture

```
┌──────────────────────────── ui/ ────────────────────────────┐
│ main_window.py  MainWindow: docks, menus, actions, preview   │
│                 orchestration, undo history, autosave, export│
│ thumb_view.py   ThumbListModel (background thumbnails, filter│
│                 + sort) + ThumbListView / delegate painting  │
│ image_view.py   ImageViewer: zoom/pan, before-after split,   │
│                 overlays (grid/blinkies/crop/control points) │
│ edit_panel.py   EditPanel: 14 collapsible sections bound to  │
│                 paths in the adjustment tree                 │
│ compare_view.py CompareView: 2-up / 4-up comparison panes    │
│ printing.py     fit-to-page print helpers (QPainter/QPrinter) │
│ widgets.py      SliderRow, CollapsibleSection, Histogram,    │
│                 CurveEditor (monotone cubic, interactive)    │
│ dialogs.py      ExportDialog, PreferencesDialog, About       │
└──────────────────────────────────────────────────────────────┘
             │ signals (adjustmentsChanged, toolRequested, …)
┌─────────────────────────── engine/ ─────────────────────────┐
│ rawio.py     RAW via rawpy (linear, camera WB, no auto       │
│              bright) + raster via Pillow/OpenCV; EXIF reader │
│              (TIFF/JPEG), embedded-preview thumbnails        │
│ ops.py       pure numpy/OpenCV pixel operations (WB, expo,   │
│              camera-look curve, ADL, Picture Control, curves,│
│              LCH, light&colour, booster, lens, geometry,     │
│              retouch, portrait, NR, sharpness)               │
│ pipeline.py  fixed 13-stage develop(): ImageData + adj → sRGB│
│              float32; histogram, clip stats, output size     │
│ service.py   PreviewService: one worker thread, latest-wins, │
│              caches decoded previews + "before" renders      │
│ export.py    full-resolution render + JPEG/TIFF/PNG writer,   │
│              colour space, ICC/EXIF embedding, templates     │
│ icc.py       sRGB / Adobe RGB / Display P3 conversion + ICC   │
│              v2 matrix/TRC profile generator                  │
│ exifcopy.py  EXIF block builder from read_metadata()          │
│ thumbs.py    disk thumbnail cache (JPEG keyed by path/mtime) │
└──────────────────────────────────────────────────────────────┘
             │ plain dicts / JSON
┌─────────────────────────── model/ ──────────────────────────┐
│ adjustments.py  schema defaults, normalize/merge, JSON,      │
│                 presets (.json in LOCALAPPDATA)              │
│ sidecar.py      XMP read/write (mdat/sdc interop + darkframe ns),│
│                 label palette, .dfadj.json adjustment files         │
│ catalog.py      SQLite catalog (folders, files, metadata)    │
└──────────────────────────────────────────────────────────────┘
```

## Concurrency

* **Thumbnails**: `ThumbListModel` uses a `ThreadPoolExecutor(4)`; results are
  delivered to the GUI thread through a Qt signal.  RAW thumbnails come from the
  camera's embedded full-size JPEG preview decoded at 1/8 DCT scale (fast).
* **Preview**: `PreviewService` has a single worker; each request bumps a
  generation counter so stale results are dropped.  Decoded preview images are
  cached (2-entry LRU) and a "before" (default-adjusted) render is cached per
  path so before/after toggling is instant.
* **Export**: `BatchExportWorker(QThread)` writes files sequentially and reports
  progress; the UI stays responsive and can cancel.

## The develop pipeline (stage order)

1. White balance multipliers (linear light) — camera/as-shot base temperature
   estimated from RAW WB multipliers; presets and colour-temperature map through
   a blackbody approximation; gray-point samples the displayed image.
2. Exposure compensation (linear multiply, 1 EV = ×2).
3. Linear → sRGB OETF, then for RAW files the calibrated `CAMERA_LOOK_CURVE`
   (see `docs/research/highlight-reconstruction.md`).
4. Active D-Lighting (local tone mapping + highlight protection).
5. Picture Control (style + detailed settings + colour blender/grading + custom
   curve + monochrome filter/toning; effect-level blend).
6. Levels & Curves (RGB and per-channel LUTs), LCH (lightness/chroma/hue).
7. Light & Color palette (brightness, contrast, highlight/shadow protection,
   D-Lighting HS, saturation).
8. Color Booster.
9. Lens corrections (distortion, CA, vignette, fisheye, PF flare, diffraction).
10. Geometry (rotate, straighten, perspective, crop).
11. Retouch (dust-off reference diff + inpaint, spot inpaint, colour control
    points with radial × colour-similarity masks, red-eye).
12. Portrait (skin softening, impression balance).
13. Detail (noise reduction/moiré, sharpening) — final clip to [0, 1].

Each stage is gated by `adj["enabled"][section]`; disabled sections are skipped.

## Stage cache & memory model

* `pipeline.StageCache` stores two checkpoints keyed by `(image.cache_uid,
  adjustments, dust_ref)`:
  * **stage 5** — display RGB after Picture Control plus optional pre-shoulder
    `headroom` (RAW only, when highlights exceed 1.0);
  * **stage 10** — display RGB after Geometry.
  Editing Detail/Retouch re-uses the stage-10 checkpoint; editing Light &
  Color or earlier re-uses the stage-5 checkpoint (Light & Color and later are
  applied to a read-only view; all ops return new arrays / copy before
  mutating).
* Budget is derived from installed RAM: 26 MP when ≥12 GB total RAM,
  otherwise 4.5 MP; a commit-charge guard refuses to store large frames when
  free commit is low.  Larger frames run uncached rather than risk paging.
* Large-frame ops are row-blocked (`_row_blocks`, `_BLOCK_ELEMENTS = 1 M`) or
  in-place; `_scale_by_2d` avoids materialising a 3-channel mask on ≥8 MP
  frames. See `docs/research/performance-memory.md`.
* RAW decode uses LibRaw `Reconstruct(3)` highlight reconstruction; the camera
  look applies an exponential highlight shoulder (`CAMERA_LOOK_SHOULDER=0.85`)
  and returns headroom for Picture Control / Light & Color recovery.
* Detail: luma-channel bilateral/NLM denoisers and luminance-only USM
  (`ops.luma_usm`) avoid colour blotches and chroma fringes.
* Export / Save As exposes a **RAW demosaic** option (Default fast path, AHD,
  DCB, DHT, PPG, AAHD, VNG, Linear) carried through `render_full` /
  `export_image` and batch job dicts; explicit algorithms decode at full
  resolution before resizing so the chosen demosaic is actually executed.
* Batch export worker count is memory-capped (`_auto_export_workers`) by
  available commit charge (~1.5 GB/worker + 1.5 GB headroom, max 4).
* `PreviewService` retains a full-resolution decoded frame in its preview
  cache only when system commit headroom is ≥ 2.2 GB; otherwise full-res frames
  are still used for the current render but not cached.

## Workspace layouts & themes (UI)

* `darkframe/ui/layouts.py` defines six built-in workspace presets (Develop,
  Browse, Cull / Light Table, Edit Focus, Compare, Minimal) with dock
  visibility/widths, toolbar/utility bar, histogram/navigator, filmstrip,
  thumbnail size and view mode. `MainWindow` adds `Window ▸ Workspace Layouts`
  (shortcuts `Ctrl+Alt+1…6`), Save Current Layout as Preset, Delete Current
  Layout Preset and Reset. Custom layouts capture full Qt `saveGeometry()` /
  `saveState()` plus flags, stored as JSON in QSettings `workspace/layouts`.
* The active layout id (`workspace/active_layout`) and last window state
  (`workspace/last_state`, `workspace/window_geometry`) persist across runs;
  manual panel changes mark the active layout as "custom" so the tweaked state
  is restored next launch. `MainWindow(restore_workspace=False)` is used by
  tests for isolation.
* Themes live in `theme.py` (`BUILTIN_THEME_SEEDS` + `derive_theme_tokens`):
  14 built-ins, custom theme JSON, menu swatch icons (`theme_swatch_icon`) and
  `Ctrl+Alt+T` next-theme cycling.

## Thumbnail decoding safety

* `rawio.extract_embedded_thumb` decodes the embedded RAW JPEG preview via
  Pillow (`draft("RGB", ...)` reduced DCT decode, `exif_transpose` when the
  embedded JPEG carries an orientation tag) rather than `cv2.imdecode`.
  OpenCV's `imdecode` was observed to corrupt the heap when called from the
  multi-threaded thumbnail pool concurrently with preview pipeline OpenCV work
  on Qt offscreen/minimal builds; Pillow is thread-safe here and equally fast
  for reduced thumbnails. LibRaw extraction itself stays short (bytes copied
  inside the `rawpy.imread` context) and the resize path keeps cv2 only on the
  already-decoded uint8 array.

## Persistence

* Sidecar `<image base>.xmp` written next to the image (autosave after 1 s idle,
  also on switch/exit/close).  Contains standard XMP (`xmp:Rating`,
  `xmp:Label`), compatible `mdat`/`sdc` tags and the full adjustment
  tree as JSON in the `darkframe` namespace.
* Catalog `%LOCALAPPDATA%\Darkframe\catalog.db` caches file metadata,
  ratings/labels/protection and adjustment JSON; sidecar wins on load.
* `QSettings` (`HKCU\Software\Darkframe\Darkframe`) holds UI preferences
  (preview resolution, export defaults, autosave, thumbnail size, last folder).
* Thumbnail cache `%LOCALAPPDATA%\Darkframe\ThumbCache\<sha1>.jpg`.

## Threading / lifetime notes for contributors

* `ImageViewer` stores the numpy array and its `QImage` view together (the
  QImage references the numpy buffer — keep `self._buf` alive).
* `EditPanel` binds controls to paths in the adjustment tree; `_loading` flag
  suppresses signal storms while syncing.  UI-only selectors live in the tree
  under `*_ui` keys (`blender_ui`, `grading_ui`, `lch.ui_*`, `levels_curves.ui_channel`).
* Crop editing renders with `geometry.crop = None` (so the viewer shows the full
  straightened frame) and commits the normalised rect to the tree on Proceed.
