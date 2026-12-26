# Golden-Image Regression Testing

## Purpose

Catch *unintended* pixel changes while refactoring memory layout or math.
Image-processing code tends to change subtly when loops are vectorised or
buffers are made in-place; a golden comparison turns that into an immediate,
measurable diff instead of a visual bug report months later.

## How it works

The harness (development scratch script `check_golden.py`, not shipped)
renders a fixed set of images × adjustment cases before and after a change:

- **Images**: a procedural RGB gradient scene (`synth`), a synthetic RAW-like
  linear scene with camera WB (`synth_raw`), and the preview of
  `qa/sample_images/DSC_3497.NEF` (`nef`, max_side=640).
- **Cases** (≈28 per image): default, WB temperature/auto/gray-point,
  exposure, Active D-Lighting, Picture Control styles (Standard/Vivid/Mono/
  Portrait/creative), Levels & Curves, LCH, Light & Color, Color Booster, lens
  manual/auto distortion+CA+vignette, Geometry (crop/rotate/perspective),
  Retouch, Portrait, Noise Reduction (all methods), Sharpness (sharpening /
  unsharp / channels).
- Golden arrays are saved as `.npy` float32 and compared case-by-case:
  `identical` if `max(abs(diff)) == 0`, otherwise report max abs diff.

## Results recorded during the R&D pass

| Change | Golden outcome |
| --- | --- |
| Clarity / clarity_color rewrite (in-place guided filter) | 84 identical, 0 differing |
| Local D-Lighting memory rewrite | identical (0 diff) |
| Lens radial-axes/remap rewrite | 78 identical, 6 differing — float-noise only, max diff 2.8e-6 … 1.15e-5 (lens cases) |
| Active D-Lighting in-place, highlight_shadow in-place, Levels LUT | identical |
| Camera-look shoulder (k=0.85) + RAW Reconstruct(3) | intentional differences on highlights / RAW cases; non-highlight cases unchanged |
| Luma denoisers, luma USM | intentional differences on noise/sharpness cases |
| Historical full suite at the time of this pass | 113 passed (see current README for the current test count) |

Float-only differences up to ≈1e-5 are accepted for refactors (they are below
one 16-bit LSB and come from different summation order in remap/filter ops);
any larger unexplained diff must be investigated.

## Re-running

```bash
# from repo root, after implementing a change:
.venv/Scripts/python.exe <scratch>/check_golden.py -v   # prints differing case names + max diffs
.venv/Scripts/python.exe -m pytest tests/ -q
```

A version of this harness lives in the test suite as algorithm-level
assertions (`tests/test_improvements.py`: shoulder roll-off/headroom, luma USM
chroma preservation, noise-reduction range/edge retention), plus all existing
engine tests for the full pipeline.
