# Algorithm: Tuned Luma Denoisers

**Location**: `darkframe/engine/ops.py` — `apply_noise_reduction()`
**Benchmark**: `tools/bench_denoise.py`; evidence in `docs/research/denoising.md`

## Design

All methods work on the **Y channel of YCrCb** (perceptual luma), then blend
with the original: `out = orig·(1−s) + smooth·s`, `s = luminance/100`
(`strength = max(luminance, 0.65·edge)/100` feeds the kernel parameters).
Working in luma avoids the RGB-bilateral colour blotching and leaves the
colour NR stage (Gaussian-smoothed Cr/Cb) independent.

| Method | Kernel (s = strength 0..1) |
| --- | --- |
| `faster` | bilateral d=3, σc = 0.02 + 0.10·s, σs = 2 + 4·s |
| `better` | two-pass bilateral d=5: (σc 0.02+0.06·s, σs 2+3.5·s) then (σc 0.015+0.045·s, σs 2+3·s) |
| `camera_compatible` | bilateral d=5, σc = 0.02 + 0.12·s, σs = 2 + 4.5·s |
| `better2013` | OpenCV NLM on 8-bit luma, template 5×5, search 9×9, h = max(1, 2 + 22·s) |

Post-NR `sharpness` uses `ops.luma_usm` (amount/100·0.8, radius 0.8·rs).

## Why smaller sigmaColor

The bilateral range sigma decides which intensity differences count as
"same surface".  On real textures, large σc (old formulas 0.03–0.20) merged
texture into flat areas at high strength (texture retention dropped to 0.76–0.87
at 75 %); lowering σc preserved detail while PSNR stayed equal or improved.

## Results (DSC_3538 100 % crop + synthetic noise; PSNR dB / tex retention)

| Strength | faster | better | camera_compatible | better2013 |
| --- | --- | --- | --- | --- |
| 30 % | 29.24→29.64 / 1.043 | 29.55→29.80 / 1.037 | 30.01→29.83 / 1.017→1.032 | 29.24→29.60, 122→54 ms |
| 50 % | 27.43→28.16 / 1.043 | 27.94→28.37 / 1.033 | 28.68→28.48 / 0.974→1.010 | 27.60→28.47, 120→45 ms |
| 75 % | 25.74→26.86 / 1.021 | 26.32→27.06 / 1.004 | 27.25→27.25 / 0.870→0.942 | 26.26→27.53, 128→49 ms |

(Arrows `old→new`; tex = std(Laplacian(out))/std(Laplacian(clean)), 1.0 means
fine detail fully retained.)

## Rejected alternatives

- Self-guided filter denoise: over-smoothed real texture (tex 0.66–0.83).
- Stronger two-pass bilateral (old "better"): texture loss.
- Joint guided chroma (guide=luma): improved chroma RMSE 0.0499→0.0446 but
  3.4× slower; backlogged.
- Neural denoisers / proxy-NLM / float NLM: see `docs/research/backlog.md`.

## Limitations

- NLM is 8-bit internally → potential banding on very smooth gradients.
- Display-space denoising, not Poisson–Gaussian raw-domain noise modelling.
