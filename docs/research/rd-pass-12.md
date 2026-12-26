# R&D pass 12 — default original viewing and dedicated Auto-Edit tab

**Status:** COMPLETE — 2026-12-25.
**Base commit:** `4fa7c74` (Darkframe private QA snapshot).

## Changes

- **Dedicated Auto-Edit tab.**
  - New `darkframe/ui/auto_edit_panel.py` holds every automatic-editing control
    under the **Auto-Edit (Smart Enhance)** section: Scene Mode, Strength,
    auto-straighten, auto-crop/deskew, Analyze, Auto-Edit, Batch Auto-Edit and
    the proposal/summary box.
  - The right dock tabs are now **Edit · Auto-Edit · Info · Versions**. The
    manual **Edit** palette contains only the 14 manual adjustment sections;
    Auto-Edit is no longer buried at its bottom.
  - Auto-Edit signals, proposal state, status clearing on image switch and
    batch actions are wired to `MainWindow.auto_panel`; nothing in the Auto-Edit
    tab runs unless the user clicks Analyze or Auto-Edit.

- **Default viewing is the unedited file.**
  - `rawio.load_embedded_preview()` decodes the camera's own full-quality
    embedded JPEG preview for RAW files (normalised/flipped, rotated as needed,
    resized only for the fast preview; full resolution on 1:1 zoom).
  - `PreviewService` uses that original preview whenever the adjustment tree is
    the default identity tree, and returns `original_preview=True` metadata;
    any real adjustment (manual or an applied Auto-Edit) switches to the RAW
    develop pipeline.
  - Compare panes use the same original preview for unadjusted RAW files.
  - Status bar reports `Original W×H • full-quality file preview` (or
    `Original W×H • 1:1`) for this path.
  - Removed the stale QA sample sidecars that had saved edited adjustments, so
    the sample folder also opens unedited.

- **QA driver / docs.**
  - `qa_runner` waits for the original/preview status instead of only
    `Preview`, and explicitly enters grid mode before the first capture.
  - README documents the default original view and the Auto-Edit tab.
  - New regression tests cover default original preview vs edited develop,
    identity adjustment state, and Auto-Edit tab separation.

## Verification

- Test files pass individually: `test_color` 4, `test_engine` 48,
  `test_improvements` 85, `test_no_network` 3, `test_ui` 42 — **182 tests**.
- Source GUI QA run produces all 8 screenshots; `02_viewer.png` reports
  `Original 1600×1067 • full-quality file preview` with no modified dots.
- Auto-Edit tab screenshot confirms the section is under its own tab and the
  Edit palette no longer includes it.
- Frozen `dist/Darkframe/Darkframe.exe` rebuilt (12,284,657 bytes) and smoke-tested in a normal GUI QA run: **8/8 screenshots**, status shows `Original 1600×1067 • full-quality file preview`; no Auto-Edit section in the Edit tab, no automatic edit dots.

## Files

- New: `darkframe/ui/auto_edit_panel.py`
- Changed: `darkframe/ui/edit_panel.py`, `darkframe/ui/main_window.py`,
  `darkframe/engine/rawio.py`, `darkframe/engine/service.py`,
  `darkframe/ui/qa_runner.py`, `tests/test_ui.py`,
  `tests/test_improvements.py`, `README.md`, docs images.
