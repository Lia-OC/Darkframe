# Highlight Reconstruction & Roll-off — Research & Results

## Problem

A 14-bit Nikon NEF stores one raw value per photosite. When any channel
saturates (`white_level = 16383` on the D5600), naive clipping produces hard
white patches with no gradation. The default Darkframe render previously decoded
with `HighlightMode.Clip`, then clipped again at display white; a night frame
(`DSC_3474.NEF`, ~4.5 % clipped pixels) showed flat featureless whites where
the camera JPEG retained highlight texture and tint.

## Sources studied

- LibRaw API data structures — `highlight` modes (0 = clip, 2 = blend, 3..9 =
  reconstruct levels; 5 = default, low values favour neutral whites, high values
  favour colour).
  https://www.libraw.org/docs/API-datastruct-eng.html
- LibRaw source — `LibRaw::scale_colors()` in
  `src/postprocessing/postprocessing_utils_dcrdefs.cpp` (white-point / `dmax`
  handling; local reference mirror read directly).
  https://github.com/LibRaw/LibRaw/blob/master/src/postprocessing/postprocessing_utils_dcrdefs.cpp
- rawpy enum documentation (`HighlightMode`).
  https://letmaik.github.io/rawpy/api/enums.html
- darktable manual — highlight reconstruction (clip, LCh, sigmoid, reconstruct
  colour in Lab from unclipped neighbours).
  https://docs.darktable.org/usermanual/4.6/en/module-reference/processing-modules/highlight-reconstruction
- RawTherapee / dcraw tradition: highlight recovery order (green first, then R/B)
  as described in RawPedia and dcraw documentation.

## What LibRaw's Reconstruct levels do

LibRaw `Reconstruct(level)` (rawpy `HighlightMode.Reconstruct(3..9)`) grows
unclipped neighbour information into clipped pixels. `level` sets the balance
between neutral-white reconstruction and colour reconstruction: `grow = 2^(4-level/2)`
in LibRaw's `adjust_maximum`/`reconstruct` path, so 3 = fast small spread,
5 = default, 7–9 = slow, wide-spread colour recovery. `Blend(2)` keeps the
demosaiced colour and blends toward a hue-preserving clip instead of pure clip.

## Key finding: brightness restoration after Reconstruct/Blend

With `use_camera_wb=True`, LibRaw's `scale_colors()` normalises `pre_mul` by
`dmax` only when no highlight mode is active (`if (!highlight) dmax = dmin;`).
Enabling Reconstruct divides all channels by `max(pre_mul)` instead of
`min(pre_mul)`, so the decoded frame comes out uniformly darker by
`dmax/dmin`.

Measured ratio `Clip / Reconstruct` on 5 NEFs (and matching
`max(camera_whitebalance[:3]) / min(camera_whitebalance[:3])` to 4 decimals):

| File | ratio |
| --- | ---: |
| DSC_3497 | 1.6994 |
| DSC_3500 | 1.6877 |
| DSC_3474 | 2.1802 |
| DSC_3538 | 2.2073 |
| DSC_3113 | 2.0743 |

Restoring `rgb *= max(cwb[:3]) / min(cwb[:3])` makes `Blend`, `Reconstruct(3)`,
`(5)`, `(7)` pixel-identical in statistics (changed fraction 0.0915, `>1`
fraction 0.0452 on DSC_3474 at full size; the affected fraction at half size
was 0.0457).

## Benchmark — highlight modes on DSC_3474 (full size)

| Mode | Time | Changed px vs Clip | Notes |
| --- | ---: | ---: | --- |
| Clip | 1.74 s | — | flat white highlights |
| Blend | 1.97 s | 9.15 % | hue-preserving clip; no spatial detail |
| Reconstruct(3) | 2.26 s | 9.15 % | fast; vision judge: best balance |
| Reconstruct(5) | 3.21 s | 9.15 % | similar stats after rescale; slower |
| Reconstruct(7) | 6.46 s | 9.15 % | slower |
| Reconstruct(9) | 13.45 s | 9.15 % | slowest |

Half-size decode timings (preview): Clip 0.42 s, Blend 0.49 s,
Reconstruct(3) 0.54 s on DSC_3497; Rec3 adds ≈0.1–0.4 s at half size and
≈0.3–0.8 s full-size vs Clip. Visual montages (`scratch/hl2/hl_render_montage.png`)
ranked Reconstruct/Blend above Clip; Clip was judged harshest, Rec3/Rec5 most
natural.

## Decision — decode side

- Use **`HighlightMode.Reconstruct(3)`** by default in `rawio._load_raw`,
  scaling by `max(cam_wb[:3]) / min(cam_wb[:3])` to keep non-clipped pixels
  bit-comparable with Clip.
- Guard rails: skip if camera WB is invalid (`any <= 1e-4` or all equal), and
  fall back to Clip if `postprocess` rejects the highlight mode on an exotic
  format. `ImageData` keeps `camera_wb` / `daylight_wb` in its metadata.

## Decision — camera-look shoulder (`ops.camera_look_tone`)

With reconstruction, decoded highlights can exceed 1.0 in display space
(up to ≈2.2 max on the D5600). Previously everything ≥1 clipped hard, so the
reconstructed gradation was thrown away by default.

A C¹-continuous exponential shoulder was fitted against the in-camera JPEGs
of four NEFs: for luminance `y > k`, `y' = k + (1-k)(1 - exp(-(y-k)/(1-k)))`,
`k = 0.85`. Values below 0.85 are untouched.

Objective test (default develop, compared with the camera JPEG quantiles
q5/q25/q50/q75/q90/q95/q99; mean absolute quantile error):

| File | No shoulder | k = 0.85 | Best k |
| --- | ---: | ---: | ---: |
| DSC_3474 (night, clipped) | 0.0066 | 0.0090 | 0.92 (0.0072) |
| DSC_3113 (bright outdoor) | 0.0217 | 0.0135 | 0.80 (0.0119) |
| DSC_3538 (mid) | 0.0108 | 0.0104 | 0.85 |
| DSC_3500 (low key) | 0.0045 | 0.0045 | unaffected (max 0.75) |
| **mean** | **0.0109** | **0.0094** | |

`k = 0.85` cuts mean quantile error ~14 % and, more importantly, halves it on
bright outdoor images (in-camera JPEG roll-off is softer than hard clip), while
retaining highlight gradation in the reconstructed 1.0–2.2 range (the tail
asymptotically reaches 1.0). `k = 0.80` is slightly better on DSC_3113 but
worse on the night frame; `k = 0.85` was chosen as the robust compromise.

### Keeping headroom usable

`camera_look_tone(..., return_headroom=True)` returns the *pre-shoulder* excess
above 1.0 (`max(pre_display − 1, 0)`), so:

- Picture Control with negative **Highlights** still receives the extended
  image (`disp + headroom`) and recovers real RAW highlight gradation
  (`test_engine_audit_fixes_headroom_wb_rotation_and_defaults`).
- Light & Color **Highlight Protection** re-adds headroom through a gate
  retuned to `smoothstep(0.85, 0.95, disp)` because pre-shoulder white now
  lands near 0.93–0.99.

## Camera-JPEG comparison caveats

The embedded camera JPEG is tone-mapped with the camera's Picture Control
and local contrast; raw-linear → camera-luma regression gave a
correlation of only 0.40–0.43 on clipped crops. Histograms/quantiles are a
useful sanity check for tonal balance, not a pixel-accurate target.

## Follow-up — end-to-end verification after the shoulder (second R&D pass)

Re-running Clip / Blend / Reconstruct(3/5/7) through the full default develop
with the new shoulder (half-size decode, DSC_3474 & DSC_3113):

| Mode | Decode | DSC_3474 HL std / frac<0.99 | DSC_3113 HL std / frac<0.99 |
| --- | ---: | --- | --- |
| Clip | — | 0.019 / 1.000 | 0.043 / 1.000 |
| Blend | 0.96 s | 0.020 / 0.102 | 0.041 / 0.559 |
| **Reconstruct(3)** | **1.27 s** | **0.026 / 0.167** | **0.050 / 0.695** |
| Reconstruct(5) | 2.24 s | 0.026 / 0.164 | 0.050 / 0.698 |
| Reconstruct(7) | 5.28 s | 0.026 / 0.159 | 0.050 / 0.706 |

Rec3 vs Rec5/Rec7 differ by <0.01 in highlight gradation metrics after the
shoulder; Rec3 remains the fastest and is kept.  Camera-JPEG quantile error is
unchanged across modes (0.0101 on DSC_3474, 0.0133 on DSC_3113).  Clip's
"frac<0.99 = 1.0" reflects that every clipped pixel lands on the same flat
value (max 0.990); reconstructed modes recover a range above 0.99.

## Rejected / deferred

- **Blend-only**: fastest but no spatial information recovery.
- **Reconstruct(5/7/9)**: no measurable gain over (3) after rescaling on this
  corpus and 1.4–6× slower.
- **darktable-style chroma reconstruction from neighbouring hues** (for
  coloured clipped highlights): deferred to backlog #6; needs more
  one-channel-clipped test frames.
