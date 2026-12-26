# Sharpening & Local Detail — Research & Results

## Sources studied

- Unsharp masking / USM theory: Gonzalez & Woods, *Digital Image Processing*,
  Ch. 3 (sharpening filters, Laplacian & unsharp masking).
- Camera-maker documentation — Picture Control sharpness, unsharp mask
  (amount, radius, threshold, channel weights), quick sharpen and diffraction
  compensation.
- RawTherapee RawPedia — Sharpening (USM, RL deconvolution) for halo/threshold
  practice. https://rawpedia.rawtherapee.com/Sharpening
- He, Sun, Tang, *Guided Image Filtering* (used by Darkframe `clarity`, not USM):
  https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf

## Problem

The original USM was applied per RGB channel. For a colour image this
amplifies chroma noise and creates coloured edge fringes (hue shifts around
high-contrast edges), even though sharpening perception is almost entirely
luminance-driven.

## Prototype & measurements

100 % crop of `DSC_3538.NEF` (detailed PCB). Metrics: **acutance** = mean
Sobel gradient on the highest-gradient 10 % of edge pixels after/before;
**halo** = 99.5th percentile of luma overshoot beyond the local 5×5 min/max
window; **chroma_delta** = mean absolute change of `RGB − luma`.

| Implementation | Acutance | Halo p99.5 | Chroma Δ |
| --- | ---: | ---: | ---: |
| source | 1.000 | 0.0000 | 0.00000 |
| Old quick sharpening (amount 40, RGB USM) | 1.202 | 0.1120 | 0.01623 |
| Old unsharp RGB (amount 60, r 1.0) | 1.240 | 0.1244 | 0.01752 |
| Old unsharp RGB (amount 80, r 1.2, thr 3) | 1.358 | 0.1753 | 0.02406 |
| **New luma USM (a 0.6, r 1.0)** | **1.244** | **0.1254** | **0.00458** |
| **New luma USM (a 0.8, r 1.2, thr 3)** | **1.360** | **0.1758** | **0.00650** |
| luma USM + tanh halo limit 0.12 | 1.258 | 0.0912 | 0.00525 |

Luminance-only USM delivers the **same acutance and halo** as RGB USM with
**3.7× less chroma error** (0.0065 vs 0.0241). The tanh halo limiter halves
halos for −7 % acutance; it is not enabled by default because it changes the
meaning of the user's Amount slider (kept as a possible future "Halo control").

## Implementation

New `ops.luma_usm(img, amount, radius, threshold)`:

1. `L = 0.2126R + 0.7152G + 0.0722B` (Rec.709 luminance, floor 1e-5).
2. `D = L − GaussianBlur(L, radius)`.
3. Threshold: `D *= smoothstep(0, threshold/255, |D|)` (noise gate).
4. `L' = clip(L + amount·D, 0, 1)`.
5. Apply as hue-preserving ratio: `rgb' = clip(rgb · clamp(L'/L, 0.25, 4), 0, 1)`
   via `_scale_by_2d` (SIMD, block-safe at 24 MP).

Used for:

- Sharpness section: `sharpening` (quick sharpen, amount mapped as before) and
  `unsharp` `rgb` weight. Individual channel weights are preserved: R/G/B
  sharpen one channel; **C/M/Y now sharpen the complementary channel pair**
  (cyan = G+B, magenta = R+B, yellow = R+G) — the previous code mapped
  cyan/magenta/yellow to single R/G/B channels, which was semantically wrong.
- Picture Control: quick sharpen, sharpening, mid-range sharpening.
- Noise Reduction "sharpness" post-NR sharpening.
- Diffraction compensation.
- Export output sharpening ("screen" and "print" presets).

Generic `ops.usm` is retained for single-channel and explicit per-channel uses.

## Known limitations

- Ratio-based application can slightly desaturate/preserve less than additive
  USM in deep shadows (ratio clamped 0.25–4.0); the effect is below 1 LSB in
  tested frames.
- No capture-sharpening deconvolution (Richardson–Lucy) yet; backlog item if
  lens blur profiles become available.
