# Algorithm: Luminance-Only Unsharp Mask (`ops.luma_usm`)

**Location**: `darkframe/engine/ops.py`
**Used by**: Sharpness section (quick sharpening + unsharp `rgb` weight),
Picture Control sharpening, Noise Reduction post-sharpening, Diffraction
Compensation, Export output sharpening (`screen` / `print` presets).
**Related**: `docs/research/sharpening.md`

## Problem

USM on RGB channels amplifies chroma noise and creates coloured fringes on
high-contrast edges; perceived sharpness is driven by luminance.

## Algorithm

```python
L   = 0.2126*R + 0.7152*G + 0.0722*B          # Rec.709, clipped >= 1e-5
D   = L - GaussianBlur(L, radius)             # detail layer
if threshold > 0:  D *= smoothstep(0, threshold/255, |D|)
L'  = clip(L + amount * D, 0, 1)
rgb' = clip(rgb * clamp(L'/L, 0.25, 4.0), 0, 1)   # hue-preserving ratio
```

- `amount` clamped ≥ −0.85 (matching generic `usm`); negative softens.
- Ratio multiplication uses `_scale_by_2d` (block SIMD on large frames).
- Threshold in 8-bit code-value units (0–255) like the UI slider.
- Single-channel input is sharpened directly (no ratio step).

## Evidence (100 % crop of DSC_3538, detailed PCB, 0.27 MP)

| Variant | Acutance | Halo p99.5 | Chroma Δ |
| --- | ---: | ---: | ---: |
| Old RGB USM (80, r1.2, thr3) | 1.358 | 0.1753 | 0.02406 |
| **New luma USM (0.8, r1.2, thr3)** | **1.360** | **0.1758** | **0.00650** |
| Old quick sharpening (40) | 1.202 | 0.1120 | 0.01623 |
| New luma USM (0.6, r1.0) | 1.244 | 0.1254 | 0.00458 |

Same acutance/halo with **3.7× less chroma error**; new quick-sharpen is
slightly stronger at the same amount (mapping unchanged).

## Channel weights (Unsharp Mask)

- `rgb` weight → luma USM at `amount·weight`.
- `red` / `green` / `blue` → generic USM on that channel.
- `cyan` / `magenta` / `yellow` → generic USM on the complementary pair
  (G+B / R+B / R+G respectively).  *Bug fix*: the old mapping sharpened
  R/G/B for cyan/magenta/yellow, which was semantically wrong.

## Limitations

- No deconvolution (capture sharpening); ACUITY not modelled.
- Ratio application slightly differs from additive USM in deep shadows;
  tested difference negligible.  Tanh halo limiter prototyped (halves halos
  for −7 % acutance) but not exposed.
