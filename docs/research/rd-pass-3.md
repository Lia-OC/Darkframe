# R&D Pass 3 — Full QC, Workspace Layouts, Themes, Usability & Resource Guards

Third continuous-improvement pass.  All work remains local (no external
publication); commit history holds each step.

## 1. Full QC

- `pytest tests/ -q`: **115 passed** after this pass (113 before + 1 workspace/
  theme UI test + 1 preview memory-guard test).
- A latent native crash was found during QC: the thumbnail thread pool used
  `cv2.imdecode` concurrently with preview-pipeline OpenCV work; under the
  Qt offscreen/minimal platforms this corrupted the heap and surfaced later as
  an access violation inside `rawpy.imread`/`raw.postprocess` in the next
  window. Reproduced deterministically with two sequential `MainWindow`
  preview tests at the pre-pass baseline, and bisected to cv2.imdecode in
  `extract_embedded_thumb`. Fixed by decoding embedded RAW JPEG previews with
  Pillow (`Image.draft` reduced DCT decoding + `ImageOps.exif_transpose`),
  keeping LibRaw extraction short and leaving cv2 out of the thumbnail worker
  path. Full suite and offscreen multi-window repro both pass repeatedly.
- `py_compile` clean for all edited modules; AST audit clean (no bare `except`,
  no mutable default args); `pyflakes` only reports pre-existing unused imports.
- Smoke-checked all 14 built-in themes applying through `apply_studio_theme`
  offscreen; all derive complete token dictionaries with valid light/dark flags.
- Smoke-checked export formats (TIFF LZW/ZIP/none, PNG) from the previous pass
  still valid; ExportDialog demosaic option still tested.
- Reviewed `PreviewService` cache/threading, `rawio` orientation/ICC handling,
  `export.py` conflict/metadata paths, `pipeline.StageCache`, `icc.py` (ΔE2000
  < 1 vs LittleCMS), no new defects found beyond items fixed below.

## 2. Themes — 8 new built-in palettes + swatches + cycling

Added to `BUILTIN_THEME_SEEDS` (6 → 14 total):

| id | name | type | accent |
| --- | --- | --- | --- |
| `graphite_pro` | Graphite Pro | dark | `#8ab4f8` |
| `nord_frost` | Nord Frost | dark | `#88c0d0` |
| `forest_dark` | Forest Dark | dark | `#9bd27a` |
| `plum_dark` | Plum Studio | dark | `#e08cff` |
| `teal_ocean` | Teal Ocean | dark | `#2dd4bf` |
| `solarized_light` | Solarized Light | light | `#b58900` |
| `warm_paper` | Warm Paper (Light) | light | `#b45309` |
| `contrast_light` | High Contrast Light | light | `#b45309` |

- `theme_swatch_icon()` renders a small surface+accent swatch for each theme
  menu entry (usability: themes are now visually distinguishable at a glance).
- `Themes ▸ Next Theme` (`Ctrl+Alt+T`) cycles through built-in + custom themes.
- Existing custom theme builder and local JSON persistence unchanged.

## 3. Custom workspace layouts & presets

New module `darkframe/ui/layouts.py` + `MainWindow` workspace management:

- **Built-in presets** (`Window ▸ Workspace Layouts`, `Ctrl+Alt+1…6`):
  * **Develop** — Browser + Adjustments panels, histogram, horizontal filmstrip.
  * **Library / Browse** — wide Browser, Adjustments hidden, 200 px thumbnails, grid.
  * **Cull / Light Table** — both docks + filmstrip hidden, 240 px thumbnails, grid.
  * **Edit Focus** — Browser hidden, wide Adjustments + Navigator, viewer mode.
  * **Compare** — docks hidden, 2-image compare view.
  * **Minimal / Presentation** — toolbar, utility bar, docks, histogram, filmstrip hidden; viewer only.
- **Custom layouts**: `Save Current Layout as Preset…` captures window geometry
  + Qt dock/toolbar state + flags (view mode, panels, filmstrip orientation,
  thumbnail size, right tab) into QSettings JSON; custom entries appear in the
  layout menu, can be re-applied and deleted (`Delete Current Layout Preset`).
- **Persistence**: `workspace/active_layout`, `workspace/window_geometry`,
  `workspace/last_state`; manual panel tweaks mark the layout as custom so the
  exact state is restored on next start. `restore_workspace=False` constructor
  argument keeps tests isolated.
- Added `Show Utility Bar` toggle in the Window menu and `_set_*_visible`
  helpers; filmstrip orientation helper no longer forces view-mode switching
  when applied from a layout.
- Shortcuts dialog documents layout and theme shortcuts.

## 4. Usability

- Window geometry, dock layout, thumbnail size and active workspace persist.
- Export remembers the last destination folder (`export_dest_dir`, validated
  to exist, falls back to source folder); Export presets already exclude it.
- Theme menu swatches + next-theme shortcut.
- Layout presets reachable from one submenu with tooltips/descriptions.

## 5. Resource usage & engine guards

- `PreviewService` (`engine/service.py`): new `can_retain_fullres()` guard
  keeps a decoded 24 MP frame (~290 MB) + before-frame out of the cache unless
  available commit charge ≥ 2.2 GB; rendering still works on the current
  request, it just isn't retained on low-memory machines.
- Existing guards retained: StageCache RAM-derived budget, batch export worker
  commit-charge cap, full-res explicit demosaic decode escape hatch documented.

## 6. Tests added

- `tests/test_ui.py::test_workspace_layouts_theme_presets_and_utility_bar` —
  built-in presets, utility bar toggle, custom layout save/apply/restart/
  delete, all built-in theme token derivation, new theme application, swatch
  icon and theme cycling.
- `tests/test_improvements.py::test_preview_service_fullres_memory_guard` —
  threshold behaviour of full-res cache retention.
- UI fixture / direct MainWindow tests now pass `restore_workspace=False` to
  avoid cross-test QSettings contamination.
- `tests/test_ui.py::test_export_dialog_and_prefs` asserts the demosaic combo.

## 7. Outstanding opportunities

See `docs/research/backlog.md` (neural denoise, float NLM, BM3D, chroma
highlight reconstruction, chart-based colour calibration, GPU preview,
quality-preview demosaic toggle, optional quality-mode colour NR, shadow-
weighted NR).
