# Image-Quality Metrics & Validation Strategy

## Why multiple metrics

No single number captures photographic quality.  The project uses a small
battery that targets the failure modes of each stage:

| Stage | Primary metrics | Visual check |
| --- | --- | --- |
| Demosaicing | Laplacian variance (detail), high-pass chroma energy (false colour), structure correlation with camera JPEG | 100 % crops of detailed NEF region |
| Highlight reconstruction / roll-off | clipped-fraction, luma histogram quantiles (q5…q99) vs camera JPEG, highlight-region std (gradation) | montage of Clip / Blend / Reconstruct crops |
| Denoising | PSNR, luma SSIM, **texture retention** = std(Laplacian(out))/std(Laplacian(clean)), flat-region noise std | 100 % crop before/after |
| Sharpening | **acutance** = edge gradient ratio, **halo** = p99.5 overshoot beyond 5×5 local min/max, **chroma Δ** = mean | edge crop |
| Performance | wall time, peak working-set size | — |

## Reference implementations / formulas used in scratch experiments

- PSNR = `10·log10(1 / MSE)` on float RGB in [0,1] (synthetic noise tests).
- SSIM (luminance) — Wang et al. 2004: Gaussian window 11×11 σ=1.5,
  C1=0.01², C2=0.03².  (Reported as relative comparisons; implementation in
  `tools/bench_denoise.py`.)
- ΔE2000 — planned (Sharma, Wu, Dalal 2005) for colour-accuracy regression
  using a synthetic colour chart.
- Camera-look quantile error — mean absolute difference of luminance
  percentiles [5, 25, 50, 75, 90, 95, 99] against the embedded camera JPEG.

## Testing layers

1. **Unit / algorithm tests** (`tests/test_engine.py`,
   `tests/test_improvements.py`): adjustment ops behave monotonically, clamp
   correctly, preserve shape/dtype, recover headroom, preserve hue under
   luma-only sharpening, reduce noise while retaining edges.
2. **Pipeline / persistence tests**: develop, sidecar round-trip, catalog,
   batch export, ICC embedding, lens profile lookup, print/contact sheet.
3. **UI tests** (`tests/test_ui.py`): PySide6 widgets instantiate offscreen,
   model roles, filter/stacking behaviour, no-network guarantees.
4. **Golden regression** — scratch harness (see `golden-regression.md`).
5. **Visual review** — vision-assisted montages of the actual images at 100 %
   crops whenever an algorithm changes.

## Guardrail findings from this pass

- Self-guided filter denoise looked good on synthetic shapes but destroyed
  real texture (tex 0.66–0.83) → rejected after the real-crop test; this is
  exactly why synthetic-only benchmarks are not trusted alone.
- Bilateral tuning: lowering `sigmaColor` improved PSNR and texture
  simultaneously on the real crop; two strong passes did not.
- Luma-only USM produced identical acutance/halo with 3.7× lower chroma
  error.
- Highlight shoulder `k=0.85` improved mean camera-histogram match on 4 NEFs
  (0.0109 → 0.0094) and halved error on the bright frame, while a `k=0.80`
  fit was better for that frame but worse on the night frame.

## Adding a new test

- Put pure-algorithm assertions in `tests/test_engine.py` (existing stage
  tests) or `tests/test_improvements.py` (new features).
- Keep test images tiny (≤ 256 px) and deterministic (fixed `np.random.default_rng`).
- Assert invariants (range, dtype, monotonicity, headroom, speed-independent
  behaviour), not brittle exact pixel values unless testing golden numerics.
- Benchmark harnesses belong in `tools/bench_*.py`, not pytest (runtime).
