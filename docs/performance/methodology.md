# Performance Measurement Methodology

## Goals

1. Catch memory regressions before they crash 24 MP editing (the original
   blocker was an OpenCV OOM on a full-resolution Active D-Lighting edit).
2. Track time-to-preview (sub-second target), full-resolution develop, and
   export latency separately — they optimise for different things.
3. Tie every optimisation to a measurable delta on a fixed test corpus and a
   quality gate (golden images or image-quality metrics).

## Corpus & adjustments

- Full resolution: `qa/sample_images/DSC_3497.NEF` (Nikon D5600, 4016×6016).
  Two extra NEFs on the dev machine are used for brightness extremes:
  `C:/D5600/DSC_3474.NEF` (night, 4.5 % clipped) and `C:/D5600/DSC_3113.NEF`
  (bright outdoor).
- Preview: `load_image(..., max_side=1600)` → 1068×1600 (typical Develop
  preview), plus `max_side=800` for list/grid thumbnails.
- Adjustment recipes:
  - **disabled** — all sections off (lower bound: load + display encode +
    default camera-look LUT).
  - **default** — `A.default_adjustments()`.
  - **heavy** — exposure +0.4 EV, auto WB, Picture Control Vivid with clarity
    25, Active D-Lighting Normal, auto distortion + vignette 50, NR `better`
    30/30, unsharp mask 40 @ 1.0 px.

## Metrics & tooling

| Metric | How |
| --- | --- |
| Wall time | `time.perf_counter()` around `pipeline.develop` / `load_image`; `gc.collect()` before each |
| Peak RAM | Windows `K32GetProcessMemoryInfo` peak working set (`tools/bench_pipeline.py`); process-wide, cumulative max |
| Image quality | PSNR, SSIM (luminance), texture retention (Laplacian std ratio), acutance, halo percentile, ΔE (planned) |
| Bit-exactness | Scratch golden harness comparing float arrays (`max abs diff`), accepted tolerance ≤ 2e-5 for refactors |
| Regression guard | `pytest tests/` (unit/integration/UI) |

## Rules

- **Never trade correctness for speed**: refactors must pass golden checks;
  intentional image changes must be backed by metrics/visual review and
  documented in `docs/research/`.
- **Measure the whole pipeline**: isolated micro-benchmarks guide tuning, but
  decisions use end-to-end develop/load timings.
- **Watch peak memory, not just time**: many NumPy/OpenCV paths are fast but
  allocate full-frame temporaries; on 24 MP float32 RGB one frame is 290 MB.
- **One variable at a time**; re-run the baseline in the same session when
  comparing because CPU frequency, memory pressure and other applications
  shift absolute timings by ±15 %.
- **Noise in measurements**: take the minimum of 2 runs for decode timings
  (JIT/cache warm-up), median for multi-run benchmarks.

## Known measurement caveats

- Peak working-set is process-wide and includes Python/OpenCV/library
  overhead (~150–250 MB) and allocations from earlier benchmark steps; use
  deltas between steps for per-stage memory.
- OpenCV uses all cores by default; concurrent applications (e.g. Blender)
  can skew timings substantially — observed up to 3× on a loaded machine.
- NLM (`better2013`) timings depend strongly on `searchWindowSize`; see the
  tuning table in `docs/research/denoising.md`.
