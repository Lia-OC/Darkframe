# Architecture Note: Two-Checkpoint Stage Cache

**Location**: `darkframe/engine/pipeline.py` — `StageCache`, `_stage_keys()`,
`develop(..., stage_cache=...)`

## Design

```
RAW/load ─► [1 WB] [2 Exposure] [3 encode + camera look] [4 ADL] [5 PC]
                                                        │
                                              checkpoint S5 (disp, headroom)
                                                        ▼
[6 Levels/LCH] [7 Light&Color] [8 Color Booster] [9 Lens] [9b Dust] [10 Geometry]
                                              │
                                   checkpoint S10 (disp)
                                              ▼
[11 Retouch] [12 Portrait] [13 Detail] ─► output
```

- **Keys**: `_stage_keys()` hashes `image.cache_uid`, the adjustment subtrees
  relevant to the checkpoint, and `dust_ref` (stage 10 only).  Because keys
  are content hashes, any change to an earlier stage invalidates the later
  checkpoint automatically.
- **Read-only cache**: `get_s5()` / `get_s10()` return the stored arrays
  **without copying** (C-level views).  Every operation after the checkpoint
  returns a new array (or copies before mutating), so the cached checkpoint
  stays immutable.  `_freeze()` marks stored arrays `writeable=False` to catch
  accidental in-place mutation during development/tests.
- **Pixel budget**: `_auto_max_pixels()` reads total physical RAM via the Windows API (ctypes): 26 MP (two checkpoints + headroom at 24 MP) when ≥12 GB RAM,
  else 4.5 MP.  `_can_store()` additionally checks free commit charge for frames
  above 4.5 MP so the cache never pushes the process into an OOM.  Frames above
  the budget run uncached (`stage_cache=None` path).
- **Headroom persistence**: S5 stores `(disp, headroom)`; a None headroom
  costs nothing.  S10 is RGB display only (headroom is consumed by stage 7 at
  the latest).

## Why these checkpoints

Interactive editing is dominated by Detail (NR/sharpen), Portrait, Retouch and
Geometry sliders — re-running stages 1–10 for a sharpness tweak wastes 2–7 s
at 24 MP.  S10 makes those edits a single stage.  Light & Color / Levels /
Lens edits reuse S5 (skipping decode-adjacent stages and PC).  RAW decoding is
cached separately (`rawio` / UI preview service).

## Memory math (24 MP float32 RGB)

- One full frame: 4016×6016×3×4 B = 290 MB.
- S5 disp + S10 disp + live frame + headroom = up to ≈1.2 GB cached; plus
  working buffers ≈0.6 GB + QImage/view ≈0.3 GB.  The 26 MP budget (≥12 GB
  RAM) leaves ample headroom; machines with <12 GB RAM (4.5 MP cache cap) only
  cache preview-size frames.

## Tests

- `tests/test_engine.py` / `tests/test_improvements.py` exercise develop with
  and without a StageCache and verify keys change with adjustments, geometry
  flips and dust references.
- Memory safety is benchmarked with `tools/bench_pipeline.py`.
