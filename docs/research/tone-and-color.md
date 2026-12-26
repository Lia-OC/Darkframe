# Tone, Colour & White Balance — Research Notes

## What was verified

- **RAW decode colour**: LibRaw (`rawpy.postprocess(output_color=sRGB,
  use_camera_wb=True, gamma=(1,1), no_auto_bright=True)`) converts the D5600
  CFA data through its camera matrix to linear sRGB and applies camera WB.
  `rawio` stores `camera_wb` and `daylight_wb` alongside metadata so the
  temperature/tint sliders can derive relative gains.
- **Camera look curve**: `ops.CAMERA_LOOK_CURVE` (tone LUT) + new shoulder
  `k = 0.85`; quantile comparison against in-camera JPEGs is documented in
  `docs/research/highlight-reconstruction.md`.
- **Colour spaces** (`darkframe/engine/icc.py`): sRGB, Adobe RGB (1998),
  Display P3 and ProPhoto RGB primaries with Bradford D65→D50 adaptation,
  Matrix/TRC and LUT-based ICC profile construction. Soft-proof profiles
  (sRGB/AdobeRGB/CMYK-ish) are selectable in export.
- **Highlight headroom** across stages: extended display values are preserved
  for Picture Control negative Highlights and Light & Color Highlight
  Protection; gate thresholds adjusted for the shoulder (0.85–0.95).

## Colour-science references consulted

- IEC 61966-2-1 (sRGB), ITU-R BT.709 primaries / Rec.709 luma coefficients.
- Adobe RGB (1998) and Display P3 primary chromaticities; Bradford
  chromatic adaptation transform.
- ICC.1:2010 — profile format (matrix/TRC, LUT tags).
  https://www.color.org/specification/ICC1v43_2010-12.pdf
- CIEDE2000 colour-difference formula (Sharma, Wu, Dalal 2005), for future
  perceptual QA.
- Camera-maker documentation on Picture Control looks (Standard, Neutral, Vivid,
  Flat, Landscape, Portrait, Monochrome, Creative Picture Controls).

## Stages reviewed but left algorithmically unchanged

| Stage | Finding |
| --- | --- |
| `apply_white_balance` | Temperature/tint gain model uses base WB from RAW metadata or 5500 K for non-RAW; gray-point sampling works in linear light (pre-encoding). Synthetic neutral tests pass. |
| `apply_exposure` | Linear-light 2^EV multiplier; correct. |
| Active D-Lighting (`apply_adl`) | Guided-filter base + shadow lift; optimised in-place (2× faster), outputs unchanged (golden verified). |
| `clarity` / `clarity_color` | Guided filter; optimised in-place; golden identical. |
| `local_dlighting` | Rewritten for memory; golden identical. |
| `levels_curves`, `lch`, `light_color`, `color_booster` | Reviewed; functional tests cover behaviour. |
| Lens corrections | PTLens a/b/c distortion + TCA + vignette; 2-D radial remap maps replace full-frame grids (golden ≤1.2e-5 float diff). |

## Open questions / backlog

- Per-camera calibrated camera-look curves (`tools/calibrate_camera_look.py`
  exists) — currently one fitted curve for the D5600 corpus.
- Optional CIEDE2000 regression on a colour chart.
- Lens profiles for additional Z-mount lenses (XML drop-in folder supported:
  `%LOCALAPPDATA%/Darkframe/LensProfiles/*.xml`).
