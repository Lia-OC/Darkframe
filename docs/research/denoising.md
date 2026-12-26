# Denoising — Research & Tuning

## Sources studied

- Buades, A., Coll, B., Morel, J.-M. *A non-local algorithm for image
  denoising.* CVPR 2005. https://ieeexplore.ieee.org/document/1467423
  (PDF: https://www.iro.umontreal.ca/~mignotte/IFT6150/Articles/Buades-NonLocal.pdf)
- Dabov, K., Foi, A., Katkovnik, V., Egiazarian, K. *Image denoising by sparse
  3-D transform-domain collaborative filtering (BM3D).* IEEE TIP 16(8), 2007.
  https://cs.tut.fi/~foi/GCF-BM3D/BM3D_TIP_2007.pdf
- He, K., Sun, J., Tang, X. *Guided Image Filtering.* ECCV 2010.
  https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf
- OpenCV `fastNlMeansDenoising` / `bilateralFilter` documentation.
  https://docs.opencv.org/4.x/d5/d69/tutorial_py_non_local_means.html
- Camera-maker documentation on noise reduction controls (luminance, colour,
  edge and sharpness sliders, method choices).

## How the methods work

- **Bilateral filter** (Tomasi & Manduchi 1998): averages neighbours weighted
  by spatial distance and intensity similarity. O(N·d²), edge-preserving; on
  RGB it treats the three channels jointly and can produce colour blotches.
- **Guided filter** (He et al.): O(N) edge-preserving smoothing via local
  linear models, excellent for tone-mapping bases (used by Darkframe `clarity`
  and `local_dlighting`), but a *self-guided* pass acts like an edge-preserving
  low-pass and strongly softens fine texture — not ideal as the final
  denoiser.
- **Non-local means (NLM)**: each pixel is the weighted average of all pixels
  in a search window, weighted by patch similarity. Very strong on additive
  Gaussian noise, preserves repeating texture; cost scales with search window
  area. OpenCV's implementation works on 8-bit images (`templateWindowSize`,
  `searchWindowSize`, `h`).

## Experiments

Three test sets:
1. Synthetic colour scene (gradients, shapes, fine stripe texture) with added
   luma + chroma Gaussian noise.
2. Real 100 % crop of a developed D5600 NEF (detailed PCB) with synthetic
   noise σ = 0.02 + 0.045·(lum/100) at luminance strengths 30/50/75 %.
3. Smooth gradient banding check for 8-bit NLM.

Metrics: PSNR, SSIM (luminance), texture retention = `std(Laplacian(out)) /
std(Laplacian(clean))` (1.0 = preserves fine detail), runtime on the 0.27 MP
crop.

### Results (real NEF crop + noise)

| Strength | Method | Old PSNR / SSIM / tex / ms | New PSNR / SSIM / tex / ms |
| --- | --- | --- | --- |
| 30 % | faster | 29.24 / .8859 / 1.056 / 8 | **29.64 / .8968 / 1.043 / 6** |
| 30 % | better | 29.55 / .8957 / 1.045 / 9 | **29.80 / .9027 / 1.037 / 10** |
| 30 % | camera_compatible | 30.01 / .9055 / 1.017 / 9 | 29.83 / .9016 / 1.032 / 7 |
| 30 % | better2013 (NLM) | 29.24 / .8919 / 1.057 / 122 | **29.60 / .9021 / 1.049 / 54** |
| 50 % | faster | 27.43 / .8490 / 1.080 / 6 | **28.16 / .8728 / 1.043 / 7** |
| 50 % | better | 27.94 / .8717 / 1.049 / 10 | **28.37 / .8840 / 1.033 / 10** |
| 50 % | camera_compatible | 28.68 / .8882 / 0.974 / 10 | 28.48 / .8830 / **1.010** / 6 |
| 50 % | better2013 (NLM) | 27.60 / .8699 / 1.078 / 120 | **28.47 / .8911 / 1.043 / 45** |
| 75 % | faster | 25.74 / .8088 / 1.106 / 6 | **26.86 / .8510 / 1.021 / 6** |
| 75 % | better | 26.32 / .8510 / 1.034 / 10 | **27.06 / .8698 / 1.004 / 10** |
| 75 % | camera_compatible | 27.25 / .8703 / 0.870 / 9 | **27.25 / .8679 / 0.942 / 7** |
| 75 % | better2013 (NLM) | 26.26 / .8584 / 1.092 / 128 | **27.53 / .8805 / 0.978 / 49** |

### Other prototypes tested

- **Self-guided filter denoise** (r = 2..5, eps = 0.003..0.020, 1–3 passes):
  looked good on synthetic shapes but on the real texture crop over-smoothed
  detail (texture retention 0.66–0.83, PSNR below the noisy input at strong
  settings). **Rejected** as luma denoiser; guided filtering stays where it
  belongs — local contrast bases (`clarity`, Active D-Lighting).
- **Joint guided filter for chroma** (guide = luma, target = Cr/Cb, r = 2..4,
  eps = 0.01..0.03): reduced chroma RMSE from 0.0499 (Gaussian blur) to 0.0446
  at r = 2 / eps = 0.01, but 3.4× slower on the crop and the improvement is
  modest; **backlogged** for a quality mode.
- **Two-pass bilateral with strong range sigmas** (old "better"): the
  high `sigmaColor` (up to 0.20) caused texture loss (retention 0.757 on the
  strong variant); tuning down sigmaColor was more effective than adding passes.
- **NLM template/search tuning**: 5×5 / 9×9 gave identical PSNR within 0.05 dB
  to 7×7 / 15×15 at ~1/3 the runtime (45–54 ms vs 120–128 ms per 0.27 MP), and
  the stronger `h = 2 + 22·s` beat the old `h = 2.5 + 12·s`.

## Changes adopted

All luma denoisers now work on the **Y channel** of YCrCb and apply the same
strength blend `out = orig·(1−s) + smooth·s` with `s = luminance/100`:

| Method | New algorithm |
| --- | --- |
| `faster` | luma bilateral, d=3, σc = 0.02 + 0.10·s, σs = 2 + 4·s |
| `better` | two-pass luma bilateral (σc = 0.02 + 0.06·s / 0.015 + 0.045·s; σs = 2 + 3.5·s / 2 + 3·s), d=5 |
| `camera_compatible` | luma bilateral, d=5, σc = 0.02 + 0.12·s, σs = 2 + 4.5·s |
| `better2013` | NLM on 8-bit luma, template 5, search 9, h = max(1, 2 + 22·s) |

Outcome: `faster` and `better` gain up to **+1.1 dB PSNR** and preserve fine
texture better at high strengths (e.g. 75 %: `better` +0.74 dB, tex 0.851 →
0.870; `faster` +1.12 dB). `camera_compatible` trades ≈0.2 dB at low strengths
for much better texture retention at 75 % (0.870 → 0.942) at 25 % less time.
`better2013` gains up to +1.3 dB and runs ≈2.5× faster. Colour/moiré stages
were left unchanged (Gaussian chroma smoothing + median moiré).

### Follow-up experiments (second R&D pass)

- **Downsample-proxy NLM** (NLM on 2× downscaled luma, upsampled with cubic):
  much faster in theory but destroyed fine texture: PSNR 28.47 → 26.91 at
  50 % strength and texture retention 1.04 → 0.67; at 75 % PSNR 27.53 → 24.53,
  tex 0.98 → 0.50. **Rejected.**
- **Dither before 8-bit NLM quantization** (8×8 Bayer offset): identical
  PSNR/SSIM/texture and slower (71 ms vs 46 ms); a smooth-gradient test
  (0.05→0.95 ramp, lum 25 %) showed no visible banding with or without dither
  (230 unique levels, zero steps >0.4/255). **Not needed.**
- **Joint-guided chroma denoise** (guide = luma, colour guided filter r=2,
  eps=0.0005–0.03, with 2× downsampled coefficient computation): improved
  PSNR 24.10 → 24.53 dB and chroma RMSE 0.0341 → 0.0327 on a synthetic-colour-
  noise NEF crop at 1× (44–54 ms vs 15 ms Gaussian), 24.33 dB at 2×
  downsample (20–23 ms). Gain is modest for ~2–3× cost; **backlogged** as an
  optional quality-mode colour NR, not enabled by default.
- **Luminance-adaptive shadow NR blend** (stronger smoothing in shadows,
  weaker in highlights at the same slider value): +0.2–0.3 dB PSNR on a
  signal-dependent-noise synthetic test with no highlight loss, but it changes
  the meaning of the luminance slider and costs an extra per-pixel weight pass;
  left as a possible future "shadow-weighted NR" option rather than changing
  default behaviour.

## Known limitations

- NLM still quantises to 8 bits internally (banding possible in very smooth
  gradients at low strength); see backlog #3.
- Real sensor noise is Poisson–Gaussian in linear light, while the module works
  in display space; per-ISO noise modelling is a future enhancement.
- GPU/neural denoisers not adopted (see backlog #1).
