# R&D pass 9 — full-code QC audit (top-to-bottom bug sweep)

This pass was a source-wide audit rather than a feature pass. Every engine,
model and UI module was reviewed and probed with malformed metadata, corrupt
settings, tiny frames and unusual file layouts. The fixes below are local-only
and covered by regression tests (161 tests total).

## Metadata / file I/O

| Issue found | Impact before | Fix |
| --- | --- | --- |
| TIFF export flattened Exif fields (ExposureTime, FNumber, ISO, LensModel, …) into IFD0 instead of writing a proper Exif SubIFD | TIFF exports lost camera exposure/lens metadata in standards-aware readers (including Darkframe's own metadata reader) | `exifcopy.tiff_extratags(..., include_exif=False)` writes only IFD0 tags; new `tiff_patch_exif_ifd()` appends a real Exif SubIFD linked via tag 34665 (placed before the existing GPS SubIFD patch). Applied to both single-image TIFF export and multi-frame merge TIFF output. |
| 16-bit grayscale+alpha TIFFs failed to load (`LoadError: cannot identify image file`) | Some 16-bit TIFF scans could not be opened | `rawio._load_raster` now normalizes 2-channel uint16 TIFFs (contiguous and `PLANARCONFIG_SEPARATE`) to 3-channel luminance; the same 2-channel guard was added to the 16-bit PNG path. |
| Images without EXIF lacked a UTC timestamp for GPX matching; `read_metadata` filled `datetime` from local mtime and `geotag_images` treated it as camera-local EXIF time | No-EXIF JPEG/TIFF/PNG images missed geotag matches (or matched the wrong time around DST) | `read_metadata` marks mtime-derived timestamps with `datetime_from_mtime`; `gpx.geotag_images` uses the UTC epoch mtime directly for those images and does not apply the camera timezone offset. |

## Photo source-of-truth and background workers

* **Batch Auto-Edit resurrected stale catalog data.** When an image had a sidecar
  without an adjustments payload (or its sidecar had been removed), the worker
  fell back to `catalog.adjustments` and also wrote the catalog's stale
  rating/label/protected back into the sidecar. The XMP sidecar is the source of
  truth: with a sidecar present its adjustments/rating/label/protected win; with
  no sidecar the image starts from defaults and the catalog row is only a
  fallback for an image that has never had a sidecar.
* **Folder scan could abort on one unreadable file.** `FolderScanWorker.run`
  now catches per-file metadata/build errors (skips the file and continues),
  catches top-level/DB failures, always emits `finishedScan`, and always closes
  the catalog in `finally`.

## Settings, dialogs and custom themes

* **Corrupt QSettings values crashed startup / dialogs.** Non-numeric
  `thumb_cache_max_mb`, `preview_max_side`, `slideshow_interval_s`,
  `thumb_size`, `burst_interval_s`, export defaults and layout widths/tabs raised
  `ValueError`/`TypeError` during `MainWindow.__init__`, Preferences, Export
  defaults or slideshow start. All numeric reads now go through bounded
  `_cfg_int`/`_cfg_float` helpers; `PreferencesDialog`, `SlideshowOptionsDialog`
  and `ExportDialog` use the same guarded parsing (clamped to their spin ranges).
* **Custom theme JSON could crash theming.** A corrupt `themes.json` entry with a
  list colour (`["#000000"]`), numeric accent, non-string name or unhashable
  `base` could raise `TypeError: QVariant must be holding a QColor` when applying
  or listing themes. `load_custom_themes`/`get_theme_seed`/`derive_theme_tokens`
  now sanitize colour keys to valid `#rrggbb` strings (falling back to base
  tokens), coerce/validate names and base ids, and `save_custom_theme` writes
  only sanitized values.
* **Export dialog resize mode switch kept 400 %.** Switching from Long edge
  (2048 px) to Percent clamped the shared spin box to 400 and the old code never
  reset it to 50 %. A dedicated `_on_resize_mode_changed` now resets defaults on
  mode transitions (Percent → 50, long/short edge → 2048) while preserving the
  value when toggling between long and short edge.
* **Malformed export/adj/IPTC presets.** Non-dict preset JSON or non-dict
  `settings` previously raised attribute/value errors while selecting a preset;
  preset listers/loaders/savers now validate structure/names and the dialog
  ignores bad field types safely.

## Widgets and preview service

* **HistogramWidget / CurveEditor malformed inputs.** Partial RGB histograms
  raised `KeyError` in `paintEvent`; short/NaN arrays crashed or drew outside the
  plot; `CurveEditor.set_points()` raised `IndexError` on one-element/short
  points, non-numeric values or duplicate x columns. Histograms are normalized
  to four 256-sample channels (missing channels derived from luma/RGB) and curve
  points are filtered, finite-checked, clamped, sorted and de-duplicated.
* **PreviewService before/after key with malformed geometry.**
  `_before_geom_key()` called `int()`/`float()` on raw geometry values and could
  crash a preview request when a corrupt sidecar contained non-numeric rotation,
  straighten, perspective or crop fields. Values are now coerced with finite
  fallbacks.
* **Minor guards.** `printing.target_rect` rejects non-positive/non-finite PPI
  and clamps contact-sheet cell sizes; `photoinfo` tolerates a non-numeric label;
  `thumbs.set_max_cache_mb` tolerates non-numeric values.

## Tests added / updated

* `tests/test_engine.py::test_export_carries_exif_and_icc` now verifies the real
  Exif SubIFD (`34665`) and lens/exposure fields via Pillow `get_ifd(34665)`.
* `tests/test_improvements.py`:
  `test_tiff_export_roundtrips_exif_subifd_gps_and_xmp`,
  `test_gpx_geotag_uses_mtime_utc_for_no_exif_images`,
  `test_before_after_geom_key_handles_malformed_geometry`,
  `test_batch_auto_edit_prefers_sidecar_metadata_and_ignores_stale_catalog`,
  `test_16bit_grayscale_alpha_tiff_loads`,
  `test_adjustment_and_iptc_preset_loaders_tolerate_malformed_files`.
* `tests/test_ui.py::test_corrupt_theme_widgets_and_dialogs_are_resilient`.
