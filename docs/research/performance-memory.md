# Performance & Memory — Research Notes

## Sources / engineering references

- darktable pixelpipe architecture (modular stages, mipmap/cache per pipe):
  https://docs.darktable.org/usermanual/4.6/en/darkroom/pixelpipe/the-pixelpipe-and-module-order/
  https://github.com/darktable-org/darktable/blob/master/dev-doc/pixelpipe_architecture.md
- darktable Core Concepts: https://github.com/darktable-org/darktable/blob/master/dev-doc/Core_Concepts.md
- RawSpeed — fast RAW decoding architecture: https://github.com/darktable-org/rawspeed
- LibRaw API docs: https://www.libraw.org/docs/API-datastruct-eng.html
- OpenCV performance/Ipp optimization notes: https://docs.opencv.org/4.x/
- Cache-aware / tiled image processing: classic blocked-processing practice
  (row blocks kept within L2/L3 cache, in-place buffers, avoiding 3-channel
  mask materialisation).

## What was changed

### `darkframe/engine/rawio.py`
- `_load_raw` converts the uint16 postprocess output to float32 in place
  (no intermediate float64 array) and frees the raw array before returning.
- `linear_to_srgb_extended(x)` evaluates the exact piecewise sRGB transfer
  function in 1 M-element row blocks (≈23 MB peak temporary at 24 MP instead
  of a full-frame float32 copy + masks) with extended output clamped to 4.0.
- Highlight reconstruction `Reconstruct(3)` with WB scale restoration (see
  highlight-reconstruction.md).
- `ImageData` gained a `cache_uid` field so StageCache keys can use a stable
  per-load identity without private `_cache_uid` hacks.

### `darkframe/engine/ops.py`
- `_row_blocks()` block-wise evaluation for `apply_lut`, `apply_s_curve`,
  `apply_brightness`, `camera_look_tone`, `apply_levels_curves`.
- `_scale_by_2d(rgb, mask, out=None)`: per-channel/block path for large frames
  avoids allocating a 290 MB 3-channel mask copy at 24 MP (this was the direct
  cause of an `cv2.error: Insufficient memory` crash in `local_dlighting`).
- `local_dlighting`: in-place guided-ratio computation, blockwise shadow chroma
  compensation; no full-frame temporaries.
- `clarity` / `clarity_color`: in-place gain maps.
- `apply_adl`: in-place ratio computation (≈1.5× faster, golden identical).
- `highlight_shadow`: in-place strength application (≈1.35× faster, identical).
- `apply_levels_curves`: per-channel LUT instead of per-pixel vector ops,
  bit-identical (golden).
- Lens corrections: 1-D radial axes + 2-D `cv2.remap` maps replace full-frame
  `_radial_grid`; vignette computed from 1-D axes in row blocks. Golden diffs
  only 2.8e-6 … 1.15e-5 on lens cases (float rounding).
- `usm` rewritten block-wise / in-place on the output buffer; new `luma_usm`
  (see sharpening.md) adds a 2-D detail pass, not 3-channel.
- `camera_look_tone`: new exponential shoulder + optional headroom return
  (adds one 2-D copy only on blocks where luma > 1.0).
- Denoise: all bilateral/NLM paths run on 2-D luma even for RGB input (3× less
  work than RGB bilateral); NLM search 9×9/template 5×5 (≈2.5× faster).

### `darkframe/engine/pipeline.py`
- `StageCache` now derives its pixel budget from available system RAM:
  `max_pixels = 26 MP` when the machine has ≥ 12 GB RAM, otherwise 4.5 MP. Stores a
  stage-5 checkpoint (after Picture Control + headroom) and stage-10 checkpoint
  (after geometry). Lookups return cached arrays **read-only without copying**;
  all subsequent stages are copy-on-write.
- Key includes `image.cache_uid`, adjustments, and dust reference; cache is
  invalidated when the frame changes.
- Skips allocating `headroom` when there is no excess; Stage-5 cache holds both
  `disp` and optional `headroom`.

## Baseline measurements (see `docs/performance/baselines.md` for the full table)

| Operation | Before | After |
| --- | ---: | ---: |
| Full-res default develop (`DSC_3497.NEF`, 24 MP) | 3 475 ms | see baselines.md |
| Full-res all-sections-disabled | 1 556 ms | see baselines.md |
| Full-res heavy recipe (default + ADL normal + NR + sharpening) | **OOM crash** | completes (no OOM) |
| `local_dlighting` | (OOM on 24 MP) | in-place |
| `apply_adl` | — | ≈1.5× faster |
| Denoise `better` (0.27 MP crop) | 10 ms | 10 ms (better quality) |
| Denoise `better2013` (0.27 MP crop) | 120–128 ms | 45–54 ms |

## Remaining performance opportunities (backlog)

- `better2013` NLM is still 4–5 s at 24 MP (highest-quality option; not the
  preview default). Proxy-NLM idea in `backlog.md` #2.
- Full-res texture-heavy stages (`usm`, `local_dlighting`) are memory-bandwidth
  bound; blocking is row-based, but LUT stages still do multiple full passes.
- GPU/OpenCL path (backlog #8).
