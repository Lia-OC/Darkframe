# R&D pass 10 — QC audit (COMPLETE)

**Status:** COMPLETE — finished 2026-12-25.
**Base commit:** `eedca42` (QC pass 11).

## Completed in part 1 (2026-12-24 checkpoint)

### Corrupt catalog / SQLite robustness (`model/catalog.py`)
- A corrupt `catalog.db` (`file is not a database`) previously crashed app
  startup and worker threads. `Catalog.__init__` now detects corruption
  (`not a database` / `malformed` / `corrupt` / `encrypted`), closes open
  connections, quarantines `catalog.db` (plus `-wal`/`-shm`) as
  `catalog.db.corrupt-YYYYMMDD-HHMMSS-<pid>`, logs a warning and rebuilds the
  empty catalog (sidecars remain the source of truth).
- Explicit catalog paths with a missing parent directory now create the parent
  instead of failing with `OperationalError: unable to open database file`.
- Fixed a connection leak in `_get_thread_conn`: when PRAGMA setup raised on a
  corrupt file, the newly opened `sqlite3.Connection` was not tracked and stayed
  open, locking the file on Windows so quarantine could not move it. Setup is
  now wrapped and the connection closed on failure.

### Sidecar metadata is the source of truth (`ui/workers.py`, `ui/main_window.py`)
- `build_file_record` previously carried cached rating/label/protected/IPTC/GPS
  from the SQLite cache even after the sidecar was deleted or contained only a
  subset of fields. It now resets sidecar-managed fields to original defaults
  before applying sidecar values; a cached GPS value is only retained by
  re-reading the image's own embedded EXIF GPS when the sidecar carries no GPS.
- Also hardened the incremental cache check against corrupt/typed `mtime`/`size`
  values in cached records.
- `MainWindow._select_path` now resets `rec.rating/label/protected/adjustments`
  from the selected image's sidecar (missing fields ⇒ original defaults) and
  refreshes the thumbnail model metadata, so stale cache cannot survive a
  sidecar delete/edit without a rescan.
- `BatchAutoEditWorker.run` now creates its `Catalog` inside the guarded block,
  catches aborts, always closes the catalog, and still emits `doneOk`.

### Input sanitising found by probes
- `gpx.parse_gpx` now rejects non-finite `<ele>` (NaN/inf altitude used to reach
  `write_sidecar` and raise `ValueError: cannot convert float NaN to integer`).
- `sidecar.write_sidecar` sanitises the GPS dict via `_sanitize_gps_dict` before
  formatting XMP; invalid/non-finite coordinates clear GPS instead of crashing.
- `rawio._parse_nikon_makernote` guards non-numeric MakerNote `LensSpec` values;
  `rawio._dms_to_deg` guards non-numeric/non-finite GPS DMS values.
- `dialogs`: `PrintOptionsDialog` count and `GpxGeotagDialog` selected/folder
  counts are coerced with `_safe_int` (strings/None previously raised TypeError);
  `CustomThemeDialog(None, None/unknown)` no longer fails on `startswith`.

## Completed in part 2 (2026-12-25 continuation)

### GPU / PyTorch backend fixes (`engine/torch_compat.py`, `engine/gpu_ops.py`, `engine/gpu.py`, `tools/check_torch_parity.py`)
- **PyTorch horizontal/vertical flip crash fixed**: `gpu_ops.apply_geometry_basic`
  previously used `out[:, ::-1]` and `out[::-1, :]`, which raised
  `ValueError: step must be greater than zero` on PyTorch tensors (ROCm, XPU,
  DirectML, MPS, PyTorch CPU/CUDA). Added `torch_compat.flip(x, axis=...)` and
  switched `apply_geometry_basic` to `cp.flip(...)` (bit-exact `0.000000` diff
  against CPU; `tools/check_torch_parity.py` now exercises `flip_h=True`).
- **Device-switch cache rebinding**: `gpu_ops._bind_backend()` now tracks
  `_BOUND_DEVICE` alongside `_BOUND_BACKEND`, invalidating `_SRGB_LUT_GPU` and
  rebinding `LUMA` when the active PyTorch device changes.
- **Direct lens-correction guard on Torch**: `gpu_ops.apply_lens_corrections`
  returns `None` when `_IS_TORCH` requires CUDA-only `RawKernel` remap.
- **Torch blur & bilateral cleanups**: removed a dead `inp` tensor permute in
  `torch_compat._gauss_axis_direct`, changed large-sigma `gaussian_filter` to
  downsample once before both separable axes (instead of 4 full-frame resizes),
  and precomputed plain-float spatial weights in `_bilateral_torch`.
- **Thread-safe GPU pool/cooldown state**: `gpu.free_pool`, `gpu.trim_pool`,
  `gpu.note_success`, `gpu.note_failure`, and `gpu.in_cooldown` now synchronize
  shared module state under `_LOCK`.

### Engine & file-ops hardening (`engine/ops.py`, `engine/merge.py`, `model/fileops.py`)
- **`ops.py` direct corrupt-input guards**: added `_safe_float` and
  `_sanitize_curve_points`, hardening `curve_lut`, `_curve_lut_for`,
  `_is_identity_curve`, `_is_flat_midline`, `_is_centered_hue_curve`,
  `apply_spots`, `control_point_mask_roi`, `apply_control_points`,
  `apply_red_eye`, `apply_dust_off`, and `apply_portrait_balance` against
  malformed / non-finite / wrong-type inputs.
- **`merge.py` alignment & tiny-strip HDR**: fixed `_align_to_ref` affine
  rescaling to apply the exact homogeneous transform `S @ M_proxy @ S^-1`
  (`full_warp[0, 1] *= sx / sy`, `full_warp[1, 0] *= sy / sx`) for anisotropic
  proxy aspect rounding, and added a direct weighted-fusion fallback in
  `_merge_hdr_mertens_u16` when `min(h, w) < 4`.
- **`fileops.py` companion collision safety**: added
  `_unique_dest_with_companions` so `copy_files`, `move_files`, `rename_file`,
  `preview_batch_rename`, and `batch_rename_files` no longer raise
  `FileExistsError` or silently overwrite an unrelated pre-existing orphan
  `.xmp` / `.WAV` at the destination stem, while still keeping RAW+JPEG pairs
  sharing a single `.xmp` paired cleanly within the same batch.

### UI widget & read-only sidecar hardening (`ui/compare_view.py`, `ui/image_view.py`, `ui/widgets.py`, `ui/edit_panel.py`, `ui/main_window.py`)
- **`ComparePane`**: fixed `mouseMoveEvent` pan delta to scale by the actual
  drawn `(tw, th)` from `_image_draw_rect()` (1:1 cursor tracking on portrait
  and letterboxed frames) and guarded `set_zoom_pan` against `NaN`/`Inf`.
- **`ImageViewer`**: guarded `set_zoom`, `center_on`, `_crop_handle_hit`,
  `mousePressEvent` point hit-testing, `_paint_tool_points`, `_paint_crop`, and
  `_paint_focus_box` against corrupt/non-finite coordinates.
- **`SliderRow` & `EditPanel`**: guarded `SliderRow.set_value` against
  non-finite/non-numeric values (resetting to default cleanly) and hardened
  `EditPanel._sync_all` / `_sync_special` against malformed `crop`,
  `custom_aspect`, `channels`, `blender`, `grading`, and `control_points`.
- **Sidecar-first, per-file error-guarded metadata slots (`main_window.py`)**:
  `_set_rating`, `_set_label`, `_toggle_protect`, `_save_iptc`, `_save_gps`,
  `_clear_gps`, `_paste_sections_to_selection`, `_revert_to_original`,
  `_rotate`, and `_toggle_flip` now write the `.xmp` sidecar **before**
  mutating `FileRecord` or `catalog.db` inside per-file `try/except OSError`,
  preserving catalog truth when one file is read-only and continuing the rest
  of the selection cleanly. Also guarded `_save_adjustments_file`,
  `_save_iptc_preset`, and `_delete_iptc_preset`.

### New regression tests (`tests/test_improvements.py`, `tests/test_ui.py`)
- Part 1:
  - `test_catalog_recovers_from_corrupt_database_and_missing_parent`
  - `test_build_file_record_sidecar_truth_clears_stale_metadata`
- Part 2 (`tests/test_improvements.py`, +7):
  - `test_gpx_parse_rejects_non_finite_altitude`
  - `test_sidecar_write_sanitizes_invalid_gps_dict`
  - `test_rawio_makernote_lens_spec_and_dms_guards`
  - `test_ops_direct_corrupt_inputs_resilient`
  - `test_merge_anisotropic_affine_and_tiny_strip_hdr`
  - `test_fileops_avoids_orphan_companion_collision_and_keeps_raw_jpeg_pair`
  - `test_torch_compat_flip_gaussian_and_device_rebind`
- Part 2 (`tests/test_ui.py`, +2):
  - `test_pass10_dialogs_viewer_compare_and_edit_panel_resilience`
  - `test_readonly_sidecar_write_failure_preserves_catalog_and_continues_batch`

## Final verification evidence (2026-12-25)

- **Total test count: 174 tests** — `test_color` (4), `test_engine` (48),
  `test_improvements` (78), `test_no_network` (3), `test_ui` (41).
- Core CPU suite (`DARKFRAME_GPU=0 .venv/Scripts/python.exe -m pytest --tb=short tests/test_color.py tests/test_engine.py tests/test_improvements.py tests/test_no_network.py`):
  **133 passed, RC 0**.
- Offscreen UI suite (`QT_QPA_PLATFORM=offscreen DARKFRAME_GPU=0 .venv/Scripts/python.exe -m pytest -q --tb=short tests/test_ui.py`):
  **41 passed, RC 0**.
- PyTorch backend parity (`DARKFRAME_GPU=1 DARKFRAME_GPU_BACKEND=torch DARKFRAME_TORCH_DEVICE=cpu .venv/Scripts/python.exe tools/check_torch_parity.py`, with `rotation=90`, `flip_h=True`, `crop`):
  **TORCH PARITY OK** (`max 0.00623`, `mean 0.00036`, `p99 0.00149`, 84 ms vs 180 ms CPU, RC 0).
- Live CuPy CUDA (NVIDIA GeForce RTX 3070 Laptop GPU) + PyTorch CPU + tiny-image + corrupt-input + merge QC probe:
  **TOTAL FAILURES: 0, RC 0** (PyTorch `flip_h`/`flip_v`/`rot90_flip` max diff `0.000000`).
- Zero-network static guard (`tests/test_no_network.py`): **3/3 passed**.
- Frozen `dist/Darkframe/Darkframe.exe` was rebuilt after this pass
  (validation pass below).
- Untracked `Darkframe1-4.png`, `qa/`, `release/` and read-only `C:\D5600\*.NEF`
  left untouched.

## Validation pass (2026-12-25)

Independent review of the Part 2 changes confirmed the GPU/torch, merge, ops and
UI hardening claims (full suites green, Torch CPU parity and live CuPy CUDA
parity re-run). Additional defects found and fixed:

- **`fileops.py` legacy sidecar shadowing**: a legacy `<file>.xmp` source renamed,
  copied or batch-renamed next to an unrelated canonical `<stem>.xmp` orphan was
  silently read as the orphan (metadata lost). Both canonical and legacy
  destination sidecars are now collision-checked across copy/move/rename/batch
  preview and execution; `batch_rename_files` keeps the original sidecar naming
  style when choosing a fallback destination.
- **`fileops.py` shared-companion moves**: moving a RAW+JPEG pair sharing one
  `.xmp` (or `.WAV`) into a destination with a name collision left the renamed
  second image without its companion. `move_files` now resolves companions
  before moving and duplicates the shared companion to the renamed image's stem
  (journalled for rollback).
- **`ops.py` remaining malformed-input crashes**: `apply_dust_off` (non-dict
  `dust`/`ctx`), `apply_skin_softening` (unhashable level / non-dict ctx),
  `apply_lens_corrections` (non-dict or non-numeric lens fields), and
  `apply_geometry` (non-numeric rotation/straighten/perspective, malformed crop)
  now sanitise instead of raising.
- **`sidecar.py` / `rawio.py`**: `_sanitize_gps_dict` now catches
  `OverflowError` for huge integer coordinates/altitude; MakerNote `LensSpec`
  values are checked for finiteness so `inf` cannot yield an `"infmm"` lens.
- **`ui/edit_panel.py`**: `_sync_special` no longer crashes on malformed
  `picture_control.blender` / `grading` parent containers or unhashable UI
  channel/band keys.
- **`ui/main_window.py`**: the current-image branches of `_rotate`,
  `_toggle_flip`, `_paste_sections_to_selection` and `_revert_to_original` now
  persist the candidate sidecar first via `_persist_current_sidecar` and skip
  the mutation on read-only failure (matching the batch-record behaviour);
  batch slots catch per-file `Exception` rather than only `OSError`.

New regression tests: `test_ops_malformed_containers_lens_geometry_skin_guards`,
legacy-sidecar/orphan and shared-companion move cases in
`test_fileops_avoids_orphan_companion_collision_and_keeps_raw_jpeg_pair`, GPS
huge-int and non-finite `LensSpec` assertions, malformed `EditPanel` parent
guards in `test_pass10_dialogs_viewer_compare_and_edit_panel_resilience`, and
`test_readonly_sidecar_current_adjustment_slots_not_mutated`. Re-verified:
174/174 tests pass (133 core + 41 UI), Torch CPU parity OK, live CuPy CUDA
geometry parity 0.0 diff, PyTorch direct lens fallback returns `None` as
designed, and the frozen app was rebuilt and smoke-tested.
