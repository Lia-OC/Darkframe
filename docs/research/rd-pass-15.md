# R&D pass 15 — Auto-Edit research: Auto Levels, backlit fill and white-balance confidence

Private QA pass (2026-12-28).

## Research reviewed

| Source | Idea adopted |
| --- | --- |
| RawTherapee **Auto Levels** (RawPedia; `rtengine/improcfun.cc:getAutoExp`) and darktable's basic-adjustment auto levels (derived from it) | Use a **clipping budget** (`clip %`, 0.2 % used here) to pick black/white limits; combine mid-grey and histogram-top exposure logic; use histogram spread for contrast; compress highlights instead of globally blowing them. |
| yellowdolphin **AutoLevels** (README/docs) | Detect low-contrast images and treat them differently; set sensible black/white targets and gamma/saturation; setting raw 0/255 endpoints on every image overshoots and looks unnatural, especially low-contrast frames. |
| Microsoft Research ECCV 2012, **Automatic Exposure Correction of Consumer Photographs** (zone-based region exposure + detail-preserving S-curve) | Favor region/tonal targeting (shadow fill + highlight protection) over a single global exposure lift, especially for backlit/high-DR frames. |
| Finlayson & Trezzi (2004), **Shades of Gray and Colour Constancy**; van de Weijer et al. (2007), **Gray-Edge**; color-constancy comparisons | Gray-Edge uses spatial derivatives, so large coloured surfaces bias it less than Grey-World/SoG; use an independent estimator as a confidence/agreement check rather than blindly averaging. |
| RawPedia Exposure notes / Lightroom Auto Tone discussion | Contrast and saturation are perceptually coupled (scale saturation modestly when restoring contrast); Lightroom-style tone controls are image-adaptive (automatic highlight recovery and black-point logic). |

## Changes in `darkframe/engine/auto_edit.py`

1. **Analysis tails** — `ImageAnalysis.p002` / `p998` (0.2 % / 99.8 % luma tails) computed alongside the existing percentiles.
2. **Auto Levels contrast restoration** (replaces the near-no-op white cleanup for flat frames):
   - engages when `p998 - p002 < 0.68`, no existing clipping (`clip_hi <= 0.005`, `clip_lo <= 0.03`), not low-light, and EV is small (`< 0.09`; low-contrast frames allow up to 0.25);
   - per-mode target span 0.68–0.74, bounded gain `min(1.30, target/span)`;
   - centers a levels window with slack, then chooses gamma (`ln(p50n)/ln(target_median)`, clamped `0.80..1.26`) so the median is preserved; gamma target accounts for the EV already applied in the pipeline;
   - strength scales `in_black`, `in_white` and gamma; changes summary still reports `Levels low-high` with Gamma visible in the Edit tab;
   - modest saturation coupling `+(gain-1)*18`, capped +10, for low-contrast non-card/non-portrait/non-hardware/non-low-light frames.
3. **Backlit shadow fill** — Shadow Lift now also triggers for `backlit_score > 0.32` and adds `(backlit_score - 0.28) * 42` to the p25-based shadow term (cap 36, mode caps unchanged). Black-point cleanup is skipped for backlit scenes or dark portraits so it cannot cancel the shadow fill. Highlight Protection still guards the bright areas; EV > 0.10 still scales shadow lift by 0.25.
4. **White balance Gray-Edge agreement** — new `_gray_edge_cast` computes a first-order (p=6) Gray-Edge cast in linear light. For strong estimates (`|rb| > 0.35` or `|gm| > 0.25`), disagreement with Gray-Edge damps the cast via `agree = exp(-disagreement/0.30)`, `damp = 0.5 + 0.5*agree`; subtle casts are left untouched (so uniform cool/warm scenes still correct fully). On an internal synthetic neutral-patch benchmark (8 scenes × 9 casts) the final estimator reduced mean residual log2 cast error from 0.232 → 0.211 (colourful scenes) and 0.275 → 0.232 (grey scenes) versus the pre-pass estimator; subtle casts are unaffected.
5. **Exposure stability** — scene targets for general/landscape/outdoor-urban raised from 0.40 to 0.42 and deadband from 0.09 to 0.11 EV, so naturally exposed frames such as the Z5 II meadow keep EV 0 instead of darkening; earlier anti-blowout headroom caps, no-ADL rule and high-key guard remain.

## Measurements

Synthetic low-contrast haze (320×480, full develop via sRGB linearisation), strength 60% default / 100%:

| Strength | Base mean / median / span (p1–p99) | Output mean / median / span | Clip | Levels |
| --- | --- | --- | --- | --- |
| 60% | 0.511 / 0.480 / 0.229 | 0.516 / 0.480 / **0.278 (+21%)** | 0 → 0 | 17–237, γ 1.00 |
| 100% | 0.511 / 0.480 / 0.229 | 0.520 / 0.478 / **0.322 (+41%)** | 0 → 0 | 28–224, γ 1.00 |

Synthetic backlit portrait (dark face + bright window):

| Strength | Face luma base → out | Mean base → out | Clip | Shadow / Highlight |
| --- | --- | --- | --- | --- |
| 60% | 0.206 → **0.223 (+8%)** | 0.352 → 0.369 | 0 → 0 | 16.9 / 7.0 |
| 100% | 0.206 → **0.235 (+14%)** | 0.352 → 0.381 | 0 → 0 | 28.2 / 11.7 |

Real local corpus (D5600 NEFs + Nikon HE/HE* previews) at default 60%:
- Z50 II HE: mean 0.429 → 0.427, clip 2.6 % → 0 %, shadow lift 5, WB unchanged.
- Z 8 HE: mean 0.390 → 0.388, clip 9.4 % → 0 %, HL 27, shadow 6.
- Z5 II HE: EV 0 (was −0.08), mean 0.475 → 0.467, median 0.539 → 0.536, span (p1–p99) 0.604 → 0.694 (+15 %, Auto Levels with γ 0.88), clip 0 → 0.1 %.
- D5600 hardware/card frames: brightness preserved within ~±0.02, clipping on DSC_3538 17.7 % → 1.8 %, card DSC_3113 2.8 % → 0.3 % (HL protection), no ADL.

## Tests

- `test_auto_edit_default_strength_and_anti_blowout_guards` extended:
  - normal-contrast balanced frame keeps EV 0, in_white ≥252, no clip/mean growth;
  - low-contrast haze gets Auto Levels (in_white <250, in_black >5), span improves >25% at 100 %, median/mean preserved and no clipping;
  - backlit portrait gets Shadow Lift ≥20, in_black 0, face luma +0.02, no clip/mean blowout;
  - high-key card non-blowout assertions retained.
- New `test_auto_edit_analysis_tails_and_gray_edge_white_balance`: percentile tails monotonic, Gray-Edge available on textured scenes / unavailable on 2×2, strong warm/cool casts have correct signs and confidence.
- Existing 24 auto-edit/neural tests pass. Full suite: 284 tests (280+ passed, 3 optional skips) — verified after this pass.
