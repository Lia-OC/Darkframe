# R&D pass 11 — follow-up QC fuzzing and edge-case fixes

**Status:** COMPLETE — 2026-12-25.
**Base commit:** `6442923` (Pass 10 validation).

## What was tested

Beyond re-running the full suite, dedicated probes exercised malformed/edge
inputs that the normal UI cannot produce but which can arrive from corrupt
sidecars, hand-edited presets, weird camera metadata, GPX files or API callers:

- `sidecar.py` GPS write/read around huge/infinite coordinates and altitude.
- `gpx.py` ISO-8601 and EXIF timestamps at year boundaries with UTC offsets.
- `export.py` export options, resize specs, filename templates, date-folder
  helpers and dialog destination building (including path-separator suffixes).
- `rawio.py` metadata extraction from malformed EXIF values/containers,
  `_fmt_shutter`, MakerNote lens data and rawpy WB/meta sanitisation.
- `exifcopy.py` EXIF field builder with non-finite ISO/aperture/flash/WB/focal.
- `catalog.py` upsert after sidecar GPS/IPTC fields are cleared.
- `fileops.py` Recycle Bin deletion of a RAW+JPEG pair sharing a sidecar/WAV.
- `ui/printing.py` `target_rect` / margin guards; `ui/dialogs.py` export suffix
  sanitising; `ui/edit_panel.py` huge-integer slider values; `thumbs.py` cache
  keys with corrupt mtime; `lens_profiles.py` malformed Lensfun XML values.

## Bugs found and fixed

- **`sidecar.py` GPS altitude overflow**: a finite but huge altitude
  (`1e308`) passed `_sanitize_gps_dict` and then raised `OverflowError` in
  `_format_xmp_gps_alt` (`round(inf)`). Altitude is now bounded to
  ±1,000,000 m / ignored when non-finite, and the formatter has a safe
  fallback; read-side GPS is sanitised by the same bound.
- **`gpx.py` boundary timestamps**: `0001-01-01T00:00:00+14:00` and
  `9999-12-31T23:59:59-14:00` (and EXIF local times with offsets crossing the
  datetime range) raised `OverflowError` from `astimezone()`/`timestamp()`.
  Both parsers now return `None` for out-of-range conversions.
- **`export.py`**:
  - `quality=inf`, `dpi=inf`, `bit_depth=inf` raised `OverflowError` from
    `int()`; now clamp/fall back (catch `OverflowError` too).
  - `_sanitize_resize` crashed on infinite `value`/`w`/`h`; now returns `None`.
  - `_image_date_parts` crashed on `NaN`/infinite/out-of-range mtime; now falls
    back to `0000/00/00`.
  - `render_filename_template` coerces non-string templates safely; unsupported
    format error now reports the supplied format instead of `None`.
- **`ui/dialogs.py` export suffix path traversal**: `ExportDialog.dest_for`
  appended the raw suffix from the UI to the base filename; a suffix containing
  `/../..` could escape the selected destination directory. Suffix path
  separators/invalid characters are now replaced with `_`.
- **`rawio.py` metadata hardening**: `_fmt_shutter(float('nan'))` raised
  `ValueError`; non-string `Lens` tags crashed `.strip()`; non-finite EXIF
  exposure/ISO/flash/WB/focal values leaked into metadata; invalid orientation
  values were kept; rawpy WB values could be `inf`/negative. All are now
  sanitised (finite/positive checks, safe conversions, invalid orientation -> 1,
  non-string rawpy meta keys skipped).
- **`exifcopy.py`**: `_fields()` raised `OverflowError`/`ValueError` on
  non-finite `iso`, `flash`, `wb_mode` or `focal_35mm`; all numeric fields now
  pass through a finite-number guard, and non-dict metadata is treated as empty.
- **`catalog.py` stale cache columns**: the upsert SQL used
  `COALESCE(excluded.iptc/gps/shutter_s, files.*)`, so removing GPS/IPTC from a
  sidecar never cleared the cached catalog values. Sidecars are the source of
  truth; upserts now write the freshly built values directly.
- **`fileops.py` shared companion deletion**: trashing one image of a RAW+JPEG
  pair also sent the shared `<stem>.xmp` and `<stem>.WAV` to the Recycle Bin,
  destroying the sibling's metadata. `trash_files` now keeps canonical
  stem-based sidecars/voice memos while another image with the same stem
  remains on disk (the last deletion removes them).
- **`editing/printing/thumbs/lens profiles`**: `EditPanel._sync_all` handled
  huge ints via `float()` overflow; `printing.target_rect` crashed on
  non-numeric page/mode inputs and returned NaN rects; `thumbs._key` crashed on
  malformed mtime/size; `prune_cache` crashed on non-numeric limits;
  `lens_profiles.load_lensfun_xml` accepted `nan`/`inf` focal/coeff values and
  `lookup_lens_profile` crashed on non-string lens names or non-numeric focal
  ranges — all hardened.

## Regression tests added

- `test_catalog_upsert_clears_stale_sidecar_fields`
- `test_gpx_extreme_timestamps_and_export_mtime_guards`
- `test_sidecar_altitude_bounds_and_rawio_exif_sanitising`
- `test_exifcopy_exif_fields_ignore_nonfinite_values`
- `test_fileops_trash_keeps_shared_companions_while_sibling_remains`
- `test_thumbs_cache_path_accepts_malformed_mtime`
- `test_pass10_export_suffix_and_print_rect_guards`

## Verification

- Full suite: **181 tests passed** — `test_color` 4, `test_engine` 48,
  `test_improvements` 84, `test_no_network` 3, `test_ui` 42; core and offscreen
  UI runs exit code 0.
- PyTorch CPU parity test inside the suite passes; no GPU/torch code changed in
  this pass.
- Frozen app rebuilt from this tree: `dist/Darkframe/Darkframe.exe`
  (12,380,847 bytes) + bundled `ticoraw.exe`; offscreen `DARKFRAME_GPU=1` smoke
  run on a real NEF produced all 8 QA screenshots, exit code 0.
- Untracked `Darkframe1-4.png`, `qa/`, `release/` left untouched.
