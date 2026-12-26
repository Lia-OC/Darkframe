# Algorithm: Export RAW Demosaic Selection

**Location**: `darkframe/engine/rawio.py` (`RAW_DEMOSAIC_CHOICES`,
`resolve_demosaic`, `load_image(..., demosaic=)`, `_load_raw`),
`darkframe/engine/export.py` (`render_full`, `export_image`, `_export_image_reserved`),
`darkframe/ui/dialogs.py` (`ExportDialog.demosaic_combo`),
`darkframe/ui/main_window.py`, `darkframe/ui/workers.py`.

## Option keys and mapping

| Key | rawpy algorithm | Notes |
| --- | --- | --- |
| `default` | none (AHD at full size) | keeps fast `half_size` path for resized exports |
| `ahd` | `DemosaicAlgorithm.AHD` | full-res decode required |
| `dcb` | `DemosaicAlgorithm.DCB` | cleanest fine detail, ~2.4–2.7× AHD decode time |
| `dht` | `DemosaicAlgorithm.DHT` | directional LMMSE, sharpest proxy, more chroma noise |
| `ppg` | `DemosaicAlgorithm.PPG` | fastest full-res algorithm |
| `aahd` | `DemosaicAlgorithm.AAHD` | slow, harsh |
| `vng` | `DemosaicAlgorithm.VNG` | slow, artefacts |
| `linear` | `DemosaicAlgorithm.LINEAR` | fastest, lowest quality |

`resolve_demosaic()` is case-insensitive, maps unknown keys to `None`
(default), and raises `LoadError` if the installed LibRaw build does not
support the chosen algorithm (`DemosaicAlgorithm.isSupported is False`).

## Behaviour in `_load_raw`

1. `half = max_side is not None and max(full_w, full_h) > max_side * 1.9`.
2. If an explicit algorithm is resolved, force `half = False`,
   `kwargs["half_size"] = False` and set `kwargs["demosaic_algorithm"]`.
   LibRaw's half-size path skips demosaicing entirely (identical output for
   AHD/DCB), so full resolution is decoded and then resized with
   `cv2.INTER_AREA` in `_load_raw` as before.
3. Highlight reconstruction (`HighlightMode.Reconstruct(3)` + WB scale
   restoration) still applies; if the fallback to Clip triggers, the demosaic
   setting is kept.

## UI / persistence

- Export / Save As dialog: "RAW demosaic" combo under File Format & Color,
  tooltip explains default fast path vs explicit full decode and the DCB cost.
- `ExportDialog.values()["demosaic"]`; preset save/load handles `"demosaic"`.
- QSettings key `export_demosaic` (read in `_defaults_for_export`, written by
  `_persist_export_settings` for both Export and Save As).
- Jobs passed to `BatchExportWorker` carry `"demosaic"`, forwarded by
  `_run_export_job` to `export_image(..., demosaic=...)`.
- `BatchExportWorker` also caps default concurrency by available commit
  charge (~1.5 GB per worker + 1.5 GB OS/UI headroom, max 4) via
  `_auto_export_workers()` to avoid OOM on large batch exports.

## Cost (measured, DSC_3497.NEF, JPEG q92, default develop)

| Export | Default | Explicit AHD | DCB |
| --- | ---: | ---: | ---: |
| Full res (6016×4016) | 5.98 s | — | 9.61 s |
| Long edge 2048 px | 1.27 s | 2.39 s | 6.23 s |

## Tests

- `tests/test_improvements.py::test_raw_demosaic_export_option`
- `tests/test_improvements.py::test_batch_export_worker_memory_guard`
- `tests/test_ui.py::test_export_dialog_and_prefs`
