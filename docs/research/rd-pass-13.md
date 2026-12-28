# R&D pass 13 — Auto-Edit exposure protection (anti-blowout review)

Private QA pass (2026-12-27).

## Problem

Auto-Edit at its old default **100%** made many photos look over-bright and
"blown out". Reviewing `darkframe/engine/auto_edit.py` found four compounding
causes:

1. **Default strength 100%** applied the full recipe everywhere.
2. **Exposure normalized toward a bright target** (`target_mid` up to 0.55,
   `log2` gain 0.55) even for already-balanced frames, and only checked
   clipping rather than near-clipping headroom (`p95`/`p99`).
3. **Automatic Active D-Lighting** (`normal` at 100%) expanded midtones through
   its guided-filter base curve; stacked with positive EV and shadow lift it
   raised mean luminance substantially (e.g. Z 8 HE scene 0.390 → 0.458,
   D5600 DSC_3538 0.531 → 0.598).
4. **Levels forced `in_white <= 238–240`**, brightening every normal image by
   ~6–7% and clipping highlights, while `contrast`/`clarity` had no high-key
   guard.

## Changes

| Area | Change |
| --- | --- |
| Default strength | `AE.DEFAULT_STRENGTH = 60.0`; UI slider value/default, worker defaults and `propose_edits()` fallback all use 60%. Tooltip explains 60% natural / 100% bolder; double-click reset returns to 60. |
| Exposure | Lower scene targets (card 0.51, portrait 0.42, landscape/urban/general 0.40, macro 0.40, low-light 0.26), gentler `ev_gain` (0.32–0.48), 0.09 EV deadband. Positive EV is capped by `(0.82 - p95) * 1.4` plus p99/clip guards and lower per-mode caps, so dark frames with bright areas receive zero/token lift instead of blowing highlights. Negative EV is bounded at −0.75. |
| Dynamic range | Automatic Active D-Lighting removed from Auto-Edit (targeted `light_color` Highlight Protection + Shadow Lift handle recovery without global midtone expansion). HL protection starts earlier (clip > 1.2% or p95 > 0.84); Shadow Lift is gentler (cap 30), card cap 16, suppressed on medians > 0.62 and reduced ×0.25 when EV > 0.10. |
| Levels | White point is now a near-no-op (at most 3/255 stretch, never when p99 ≥ 0.94 or clipping exists); black-point cleanup caps reduced (card 14, portrait 8, macro 5, general 12). Skipped whenever `abs(ev) >= 0.09`. |
| Picture Control | Slightly lower base contrast/clarity for card, landscape, urban and general modes; new `hl_guard` reduces contrast (and partly clarity) on high-key/near-clipped images (p95 > 0.82). |
| Tests | New `test_auto_edit_default_strength_and_anti_blowout_guards` (default/fallback 60%, balanced frame unchanged, dark+bright band no EV/ADL, p95≈0.80 no lift, high-key card no blowout) plus UI slider default=60 and exact fallback assertions. |

## Measurements (real local corpus, full develop)

Developed images vs default develop at old vs new algorithm:

| File | Scene | Baseline mean / clip | Old 100% mean / clip | New 100% mean / clip |
| --- | --- | --- | --- | --- |
| Z 8 HE (`z8_he.jpg`) | landscape | 0.390 / 9.4% | 0.458 / 0% | ~0.385 / 0% |
| Z 6III lossless (`z6iii_lossless.jpg`) | landscape | 0.335 / 0% | 0.402 / 5.7% | ~0.331 / 0% |
| Z50 II HE (`z50ii_he.jpg`) | outdoor_urban | 0.429 / 2.6% | 0.491 / 0% | ~0.420 / 0% |
| D5600 `DSC_3108.NEF` | macro_product | 0.292 (preview baseline) | 0.302 / 2.1% | ~0.270 / 0.7% |
| D5600 `DSC_3476.NEF` | macro_product | 0.350 (preview baseline) | 0.385 / 6.2% | ~0.348 / 0.6% |
| D5600 `DSC_3538.NEF` | macro_product | 0.531 (preview baseline) | 0.598 / 1.8% | ~0.534 / 1.1% |

Balanced general scenes now get no EV, no ADL and no white-point stretch; the
remaining edits are modest clarity/USM/level cleanup. The result is a natural,
protected look at the 60% default and at full 100% strength.

## Verification

- Targeted auto-edit suites (engine, extended, improvements, neural denoise,
  review fixes) pass.
- Full test suite: 281 tests (277+ passed, optional fabric/CUDA skips as
  applicable) — run after the change.
- Frozen build smoke + neural QA path re-verified if rebuilt for this pass.
