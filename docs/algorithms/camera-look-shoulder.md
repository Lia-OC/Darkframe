# Algorithm: Camera-Look Highlight Shoulder

**Location**: `darkframe/engine/ops.py` — `CAMERA_LOOK_SHOULDER`, `camera_look_tone()`
**Related**: `docs/research/highlight-reconstruction.md`

## Problem

After linear→sRGB encoding and the fitted `CAMERA_LOOK_CURVE`, RAW highlights
can still exceed display white (RAW reconstruction values up to ≈2.2 on the
D5600, pushed exposure, etc.).  Hard clipping throws away all gradation and
looks harsher than in-camera JPEG roll-off.

## Formula

For display luminance `l` (before the shoulder) and knee `k = 0.85`:

```
l' = l                                           if l <= k
l' = k + (1 - k) * (1 - exp(-(l - k)/(1 - k)))   if l > k
```

Properties:

- C¹ continuous at `k` (value `k`, derivative 1 on both sides) — no visible
  kink/banding.
- Strictly increasing; asymptote 1.0 as `l → ∞`; all output stays in [0, 1).
- Below the knee: identity (zero effect on normal tones).
- Evaluated per-pixel on luminance, then applied to RGB as a ratio
  `RGB' = RGB · l'/l` → hue and saturation preserved.
- Row-blocked implementation; only blocks with `max(l) > k` execute the
  exponential branch (`np.exp` on a block-sized copy).

## Headroom retention

`camera_look_tone(img, return_headroom=True)` returns `(out, headroom)` where
`headroom[c] = max(RGB[c] · pre_ratio − 1, 0)` for pixels whose luminance
exceeded 1.0 before the shoulder (only blocks with `max(l) > 1.0` allocate it;
`headroom` is `None` if no pixel qualifies).  Downstream:

- Picture Control negative Highlights: pipeline passes `disp + headroom` to
  `apply_picture_control`, which recovers the excess before clipping.
- Light & Color Highlight Protection: re-adds `headroom` through
  `smoothstep(0.85, 0.95, disp)` (pre-shoulder white lands ≈0.93–0.99).

## Tuning evidence

Fitted against embedded camera JPEG quantiles on 4 NEFs (q5/25/50/75/90/95/99):

| knee | DSC_3474 | DSC_3113 | DSC_3538 | DSC_3500 | mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.0066 | 0.0217 | 0.0108 | 0.0045 | 0.0109 |
| 0.80 | 0.0111 | 0.0119 | 0.0116 | 0.0045 | 0.0098 |
| **0.85** | 0.0090 | 0.0135 | 0.0104 | 0.0045 | **0.0094** |
| 0.88 | 0.0080 | 0.0168 | 0.0111 | 0.0045 | 0.0101 |
| 0.90 | 0.0075 | 0.0193 | 0.0112 | 0.0045 | 0.0106 |
| 0.92 | 0.0072 | 0.0209 | 0.0111 | 0.0045 | 0.0109 |

`k = 0.85` chosen as robust compromise (night frame slightly worse, bright
frames much better).

## Limitations

- One curve/knee applies to all cameras; per-camera calibration is future work.
- Ratio application cannot add chroma where a channel is at 0; fine for
  highlights.
- Users wanting a pure linear default could expose `CAMERA_LOOK_SHOULDER = 1.0`
  as a preference (not in UI yet).
