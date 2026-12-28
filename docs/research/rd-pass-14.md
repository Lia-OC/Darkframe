# R&D pass 14 — Undo Auto-Edit button

Private QA pass (2026-12-28).

## Request

Auto-Edit writes a non-destructive `.xmp` sidecar. Undoing it previously meant
pressing Ctrl+Z (which leaves a default-adjustment sidecar) or manually
deleting the `.xmp`. Add an explicit button in the Auto-Edit section that
fully undoes Auto-Edit.

## Implementation

- **Auto-Edit panel**: new **Undo Auto-Edit** button under Batch Auto-Edit,
  disabled until an Auto-Edit result is active for the current image. Signal
  `autoEditUndoRequested`. Panel shows whether the auto-created XMP was
  removed or the prior sidecar state was restored.
- **Baseline + sidecar snapshot**: before applying a single Auto-Edit (or a
  batch target), MainWindow records:
  - the normalized pre-Auto-Edit adjustment tree;
  - the applied Auto-Edit signature (JSON) used to check the image still
    matches the Auto-Edit result (manual edits disable the button);
  - raw bytes of all candidate XMP sidecar paths (`<stem>.xmp`,
    `<image>.xmp`, uppercase variants), plus its candidate list.
  Repeated Auto-Edit while the result is still active keeps the earliest
  pre-Auto baseline so one click undoes all stacked Auto-Edits.
- **Full undo**: restores the baseline in the UI/history, then:
  - deletes sidecar files Auto-Edit created when none existed before and no
    metadata (rating/label/protect/IPTC/GPS/snapshots) exists;
  - restores exact prior sidecar bytes when a sidecar existed before;
  - preserves sidecar metadata by rewriting the baseline state if metadata
    exists without a prior sidecar;
  - updates catalog/cache/edited marker and stops the autosave timer so the
    removed sidecar is not immediately re-created.
- **Persistence**: undo records are stored in QSettings under
  `auto_edit_undo/<sha1(path)>` (baseline + sidecar backups base64, cap 40
  recent entries). The button works after closing/reopening the app as long
  as the image still matches the Auto-Edit result. Entries are removed after
  undo or Revert to Original.
- **Batch Auto-Edit**: snapshots are captured for every target *before* the
  worker starts writing sidecars; each completed target gets an undo entry.
- **History**: undo tries to jump to the matching pre-Auto snapshot in the
  undo history; after switching images and back it sets the baseline as the
  undo point. Redo remains available for the Auto-Edit step while in history.

## Tests

- `test_auto_edit_undo_button_removes_created_sidecar_and_persists`: applies
  Auto-Edit, waits for the `.xmp`, closes and reopens MainWindow, clicks Undo
  Auto-Edit, asserts the sidecar is gone, adjustments are default, button is
  disabled and the panel reports removal.
- `test_auto_edit_undo_restores_preexisting_manual_sidecar`: writes manual
  edits + rating=3 sidecar, applies Auto-Edit, clicks undo, asserts exact
  manual exposure/clarity and rating are restored from the saved sidecar.
- Panel control test asserts button label and default disabled state.

QC: full test suite (283 tests) passes, frozen build rebuilt and smoke-tested.
