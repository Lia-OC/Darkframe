# R&D pass 16 — Auto-Edit deep audit, corpus evaluation and headroom fixes

Private QA pass (2026-12-30). Four parallel research units audited Auto-Edit
against the D5600 corpus (`C:/D5600`), the user's Nikon D5600 transfers
(`Pictures/DSLR`, `Pictures/Nikon Transfer 2/001`), the 14 HE/HE* previews in
`qa/sample_images/he_scenes`, the repo QA samples and a Canon CR3 — 62 files,
0 load failures.

## Research units

1. **Corpus audit** — re-measured proposals and full `pipeline.develop` renders
   at 60 % and 100 % on every file, plus preview-vs-develop and single-vs-batch
   comparisons.
2. **Algorithm research** — reviewed RawTherapee/darktable Auto Levels,
   AutoLevels, Microsoft Research ECCV 2012 automatic exposure, CAPE
   (skin-aware exposure), SoG/Gray-Edge colour constancy, dark-channel-prior
   dehaze, document shadow removal and filmic/AgX tone mapping; prototyped
   subject-aware metering, tone-curve synthesis, confidence-calibrated WB and
   card ROI anchoring.
3. **Code audit** — targeted synthetic probes of Auto Levels math, degenerate
   inputs, worker consistency, card-crop geometry, undo/strength interaction,
   GPU/CPU parity and memory/perf.
4. **Prototype benchmark** — five candidate patches (scene thresholds, Auto
   Levels max-channel headroom, subject-aware exposure/clip budget, neutral-patch
   WB, integrated bundle) benchmarked on the full corpus; this pass adopts the
   three safe wins (scene + Levels headroom + subject-aware exposure) plus the
   audit fixes.

## Confirmed defects fixed

| Defect (audit evidence) | Fix |
| --- | --- |
| Auto Levels derived `in_white` from **luma** tails but applied it per RGB channel: synthetic half-gray/half-saturated frame clipped **44 %** of pixels; `z5ii_he` clipped 13.4 % at 100 % (900 px) / 2.8 % (1200 px); `z5ii_hestar` 6.3 %. | Max-channel tails (`mxp95/99/998/999`) drive a headroom guard: raise the white point until max-channel p95 maps ≤ 0.94 and p99.8 maps ≤ 0.985, then re-solve gamma. Documented 0.2 % budget is now enforced; saturated frame clips 0 %. |
| High-key low-contrast bug: `w_lvl` clamped without moving `b_lvl`, producing an effective **1.82×** gain (not 1.30×) and gamma clamp 1.26; snow/white-studio median dropped −0.083. | Properly clamped centred window keeps the exact gain bound (window width ≥ 1/1.30); gamma clamp raised to `0.80..1.50`; high-key low-contrast frames skip expansion and keep EV 0; high-key contrast/clarity eased. |
| Auto Levels black-point cleanup darkens midtones with no gamma compensation (median drift −0.02..−0.056) and preview-lifted `p01` triggered the 12/255 cap. | Cleanup only when `p01 < 0.10`, caps reduced to 6/8 (4 hardware, 5 portrait), and gamma is solved from the **final** window to preserve the post-EV median. |
| `DSC_3139` pale low-contrast sky stacked −0.17 EV with expansion and clipped gamma (median −0.104). | Negative EV is skipped for pale low-contrast frames; gamma clamp covers the required 1.35; final drift at 100 % is −0.018. |
| Backlit low-contrast frames still got `in_black` from the low-contrast branch (shadow fill defeated); bright-background backlit portraits (`median > 0.62`) were zeroed. | `protect_shadows` disables the low-contrast/cleanup black point; bright-frame suppression now only applies when `backlit_score <= 0.32`; subject-aware deficit adds shadow fill. |
| Highlight protection too weak for small clipped sun areas (`hl ≈ 6`) and it was computed before Color Booster/contrast/USM added clipping; `clip_hi` counted saturated channels as blown highlights (CR3 26 % channel vs 0 % luma). | Added `clip_luma`/`clip_all`; glare/HL protection uses true luma clipping and post-Levels tail. HL formula `8 + clip_luma*1100 + max(0,p99-0.90)*90 + ...` (cap 72); max-channel tail enters `hl_guard`, and Color Booster/USM/saturation are eased. Hardware/screenshot glare floor protects small UI highlights. |
| Scene classifier knife-edge thresholds: developed-preview corpus 53/62 at 1200 px / 56/62 at 900 px (`DSC_3108` low_light, `DSC_3500/3501` macro, `z9_he` portrait, CR3 landscape). | Adopted the benchmarked scene thresholds: hardware line/edge/dense-block margins, `med_area >= 2.0`, sky-outdoor cue variants, dark saturated LED veto, card hue entropy 4.6, foliage-portrait veto and edge-density gate. |
| Single worker analysed embedded JPEG preview at 1400 px while Batch analysed developed RAW at 1200 px: 4 scene flips on NEFs, 15 cases where HL missed rendered clipping, CR3 baseline mean 0.260 vs 0.125. | Both workers use one shared `_auto_edit_baseline` (developed image with user geometry, `AUTO_EDIT_MAX_SIDE = 1200`). Single and batch now produce identical proposals. |
| Manual straighten/perspective + `include_card_crop` double-warped the detected ROI through geometry a second time. | New `propose_edits(..., geometry_applied=True)` from workers skips `_map_card_crop_through_warp`; direct API callers keep the old mapping default. |
| Strength gate non-monotonicity (90 % → 100 % dropped Levels); strength 0 wiped manual tonal edits while claiming "already balanced". | Levels gate uses unscaled `raw_ev`; strength 0 returns the normalized `base_adj` unchanged with a truthful summary. |
| Low-key `outdoor_urban` lifted EV while contrast crushed shadows (`z9_he` clip_lo 0.095 → 0.162). | Low-key outdoor guard caps positive EV at +0.05 and scales contrast/clarity/sharpen by 0.55/0.55/0.75. |
| 24 MP analysis allocated a full clipped float32 copy (+289 MB peak). | Resize first, clip the small 720 px working buffer. |

## Retained findings / future backlog

- Luminance-domain tone-curve synthesis (single hue-preserving `lch.master`
  curve with filmic shoulder) improved hazy sky span and hue drift in
  prototypes but is a larger pipeline change; keep as backlog.
- Forward-model closed-loop EV solver and spatially-aware neutral-patch WB
  showed wins in prototypes (WB synthetic cast error −55 %) but need
  interaction tuning with Levels clipping; not shipped this pass.
- `z6iii_lossless.jpg` still gains 0.35–0.52 % single-channel clip from
  contrast at 100 % (luma clip ≤ 0.02 %); acceptable saturation edge.
- CR3 metadata (`make/model/iso`) remains empty (ISO-BMFF EXIF not parsed).

## Measurements — final code at commit baseline

Full corpus 62 files (developed baseline, 1200 px, CPU), strengths 60 % / 100 %:

| Metric | Base | Pass-15 code | Pass-16 |
| --- | --- | --- | --- |
| Scene labels correct (visual labels) | — | 53/62 (1200 px) | **62/62** both strengths |
| Sum channel clip `clip_hi` | 1.896 | 1.469 (900 px audit) | **0.579 / 0.427** |
| Frames rescued >0.2 % clip | — | 76/124 | **47/62** each |
| New luma clipping >0.2 % | — | present (15 HL misses) | **0** |
| New channel clip >0.2 % | — | several | **1** (`z6iii_lossless`, luma ≤0.02 %) |
| Median drift mean | — | −0.010 / −0.0175 | **−0.0022 / −0.0040** |
| Worst median drift | — | −0.104 | **−0.0109 / −0.0182** |
| Frames with median drift ≤ −0.02 | — | 19 / 21 | **0 / 0** |

D5600 corpus (developed baseline, 60 % / 100 %):

| File | Scene | Channel clip base → out | Luma clip base → out | Median Δ | Highlight |
| --- | --- | --- | --- | --- | --- |
| DSC_3108 | macro_product | 0.42 % → 0.18 / 0.17 % | 0.17 % → 0.15 / 0.13 % | −0.004 / −0.007 | 19 / 32 |
| DSC_3113 | card_document | 3.31 % → 0.83 / 0.26 % | 0.25 % → 0.14 / 0.10 % | −0.009 / −0.016 | 11 / 18 |
| DSC_3471 | macro_product | 2.02 % → 0.25 / 0.20 % | 0.21 % → 0.11 / 0.05 % | −0.002 / −0.003 | 19 / 32 |
| DSC_3474 | macro_product | 6.15 % → 3.54 / 0.00 % | 4.06 % → 2.99 / 0.00 % | −0.003 / −0.005 | 40 / 66 |
| DSC_3476 | macro_product | 3.90 % → 0.22 / 0.15 % | 0.14 % → 0.07 / 0.02 % | −0.002 / −0.003 | 19 / 32 |
| DSC_3538 | macro_product | 18.03 % → 1.68 / 1.02 % | 0.69 % → 0.46 / 0.37 % | +0.001 / +0.002 | 19 / 32 |
| DSC_3540 | macro_product | 10.10 % → 2.10 / 1.11 % | 0.44 % → 0.33 / 0.26 % | +0.001 / +0.001 | 19 / 32 |
| DSC_3606 | macro_product | 8.89 % → 0.84 / 0.66 % | 0.21 % → 0.21 / 0.16 % | −0.001 / −0.001 | 19 / 32 |

Notable files: `z5ii_he.jpg` 100 % clip 13.41 % → **0.0 %** (1200 px);
`z5ii_hestar.jpg` 6.27 % → **0.03 %**; `z50ii_he` 2.58 % → 0 %; `z8_he`
9.37 % → 0 %; `sample.bmp` 0.48 % → 0.10 % (no EV lift); `DSC_3139` median
drift −0.018 at 100 % (was −0.104).

Single vs batch worker check on copied `DSC_3108.NEF`, `DSC_3113.NEF` and
`DSC_3500.NEF` (including straighten=3°/card crop): proposals byte-identical.
Single RAW path now takes ~1.6 s (decode + develop + proposal) vs ~0.9 s for
the old preview analysis; this is the cost of analysing the render domain.

## Tests

- New `tests/test_auto_edit_pass16.py` (9 tests): saturated-channel Auto Levels
  headroom + median; high-key low-contrast no darkening + gain bound; high-key
  EV guard cluster; low-contrast strength continuity/median; strength-0 manual
  preservation; backlit low-contrast + bright-background shadow fill; card-crop
  no double warp; resolution-stable HE scene; single/batch worker equality and
  shared geometry baseline.
- Existing Auto-Edit suites (`test_engine.py`, `test_extended_engine.py`,
  `test_improvements.py`, `test_extended_ui.py`, `test_neural_denoise.py`,
  `test_review_fixes.py`) pass; full suite: **293 tests, 290 passed, 3 optional
  skips, exit 0** (verified in background after this pass).

## Sources

- RawTherapee Auto Levels / Exposure — https://rawpedia.rawtherapee.com/Exposure
- darktable exposure / AgX / filmic — https://docs.darktable.org/usermanual/5.8/en/module-reference/processing-modules/exposure/
- AutoLevels — https://github.com/yellowdolphin/autolevels
- Wang et al., ECCV 2012, Automatic Exposure Correction of Consumer Photographs — https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/AutoExposure_ECCV2012.pdf
- Yuan & Sun, zone-based exposure — https://library.imaging.org/ei/articles/31/4/art00004
- CAPE, face-aware photo enhancement — https://pages.cs.huji.ac.il/danix-lab/cglab/projects/cape/cape-cgf-2012.pdf
- Finlayson & Trezzi (2004) Shades of Gray; van de Weijer et al. (2007) Gray-Edge — https://staff.science.uva.nl/th.gevers/pub/GeversTIP07.pdf
- He et al., dark channel prior (evaluated for a future dehaze step) — http://mmlab.ie.cuhk.edu.hk/archive/2009/dehaze_cvpr2009.pdf
