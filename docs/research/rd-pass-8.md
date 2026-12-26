# R&D pass 8 — Auto-Edit outdoor scene detection & Nikon HE/HE* corpus

Local-only pass (2026-12-24). No upstream publication.

## 1. Problem

Nikon Z 8 HE / HE* / Lossless samples (park pond, hedge and trees) were
classified as **Macro / Product / Hardware** with `hardware_detected=True`.
The dense hedge/leaf texture produced Canny/Hough edge counts comparable to a
motherboard, and the previous "overwhelming PCB structure" exception bypassed
the landscape veto (`edge_density ≥ 0.115`, `line_density ≥ 110`,
`dense_blocks ≥ 0.65`, `long_lines ≥ 20`).  A wider sample sweep found the same
class of failure on several other public Nikon HE/HE* bodies:

* Z 9 HE* (city plaza / sculpture) → `macro_product`;
* Z 9 HE (same scene, slightly darker) → `low_light`;
* Z f HE / HE* (autumn lawn, trees, hazy sky) → `card_document`;
* Z50 II HE / HE* (elevated cityscape) → `macro_product` (HE via hardware
  score, HE* via the low-saturation sharp-image macro fallback).

All of these are outdoor photographs.  The root cause was twofold: (a) edge
density was used as the dominant scene cue even though organic foliage and
dense city roofs generate the same edges as PCBs, and (b) the old landscape
cue required either a large strict-blue sky region or both sky + foliage, so
hazy/overcast skies, autumn foliage and low-skyline cityscapes fell through.

## 2. Public test corpus (CC0)

Existing local samples: RevelRaw v2 (`raw.pixls.us` originals, CC0) Z 8 HE,
HE* and Lossless, plus NIKON Z 6III lossless.  Downloaded ten additional CC0
HE/HE* NEFs from `raw.pixls.us` (URLs from the Redlamp CC0 sample manifest):

| Body | Files | Scene | Expected mode |
| --- | --- | --- | --- |
| Nikon Z 8 | HE, HE*, Lossless | park pond, hedge, trees | landscape |
| Nikon Z 6III | Lossless, HE, HE* | red shed, lawn, trees | landscape |
| Nikon Z 9 | HE, HE* | city plaza, gold sculpture, blue sky | outdoor_urban |
| Nikon Z f | HE, HE* | autumn lawn, trees, hazy sky | landscape |
| Nikon Z5 II | HE, HE* | rural fields, dark foreground, blue sky | landscape |
| Nikon Z50 II | HE (3:2), HE* (1:1) | elevated cityscape / rooftops | outdoor_urban |

The 14 developed 1400 px previews (JPEG) are kept locally as an untracked QA
corpus in `qa/sample_images/he_scenes/` with `expected.json`; the regression
test skips when that folder is absent (never committed, like the other QA
samples).  The source NEFs stay in the Hermes scratch directory.

## 3. Research basis

Indoor/outdoor and sky/vegetation scene analysis classically works on blocks
using colour moments plus texture, because pure colour fails on dark foliage
and pure texture fails on smooth distant vegetation (Funt et al., *Detecting
sky and vegetation in outdoor images*, SPIE 2000; Torralba & Oliva,
indoor/outdoor scene features: green + sky colour distribution); RGB vegetation
indices such as Excess Green (`ExG = 2G − R − B`) and HSV hue/saturation
thresholds are standard for separating foliage from soil/man-made objects;
HSV + local texture is a strong low-cost scene discriminator in recent
comparisons.  The implementation therefore combines HSV colour masks with
existing structure metrics rather than relying on a single cue:

* **vegetation**: HSV green mask (`hue 62–162°`, `S ≥ 0.18`, `V ≥ 0.12`) ≥ 18 %
  of the frame;
* **open sky**: wider blue-hue mask including pale/hazy sky (`hue 178–258°`,
  `S ≥ 0.055`, `V ≥ 0.38`) with blue dominance over R/G, plus a smooth-sky
  fraction (local Laplacian) to reject patterned desk mats / studio backdrops;
* **urban**: visible strict sky (≥ 10 %) + some vegetation (4–20 %) + dense
  architectural structure (edges ≥ 0.085 or dense blocks ≥ 0.65 or lines ≥ 80);
* **legacy** blue-sky + saturated scene cue retained for desert/coastal views.

## 4. Changes (`darkframe/engine/auto_edit.py`)

| Area | Change |
| --- | --- |
| New categories | `outdoor_urban` (**Outdoor / Urban**) recipe: EV target 0.45, restrained WB (0.42), moderate contrast/clarity/sharpening, saturation cap +3, no Color Booster; `landscape` label clarified to **Landscape / Outdoor / Nature**. |
| New analysis fields | `ImageAnalysis.sky_soft_fraction`, `ImageAnalysis.outdoor_detected`. |
| Outdoor cues | `natural_foliage_cue`, `urban_outdoor_cue`, `sky_outdoor_cue` + legacy cue → `outdoor_cue` (also `landscape_cue`). |
| Hardware veto | Any outdoor cue zeroes `hardware_evidence` unconditionally — no "overwhelming PCB structure" bypass. Verified D5600 hardware (`DSC_3108/3471/3474/3476/3538/3540/3606`) and the synthetic motherboard still have `outdoor_detected=False`, so hardware detection is unchanged there. |
| Card guards | `bright_flat_card` and the weak `text_density ≥ 0.55` card rule now require `not outdoor_cue`; frame-confirmed cards on documents still win, and Z f autumn photos no longer become `card_document`. |
| Skin/portrait | `strong_portrait` requires coherent skin plus a compact face blob, smooth skin texture (≤14) or large skin fraction (≥0.30); warm sculpture/autumn foliage no longer steals outdoor shots, while synthetic/high-key portraits remain `portrait`. |
| Classification order | card → hardware → strong portrait → outdoor (`outdoor_urban` / `landscape`) → low-light → portrait → micro/macro (`dof_ratio ≥ 2.2` only) → general. Dark blue-sky/city scenes are no longer demoted to low-light; the low-saturation sharp fallback that turned muted cityscapes into macro was removed. |
| Robustness | Non-finite/string strength values sanitize to 100 %; sky-smoothness reuses the existing Laplacian plane. |

## 5. Results

`propose_edits` on rendered 1400 px pipeline output:

| Sample | Before | After |
| --- | --- | --- |
| Nikon Z 8 HE | macro_product (hardware) | landscape |
| Nikon Z 8 HE* | macro_product (hardware) | landscape |
| Nikon Z 8 Lossless | macro_product (hardware) | landscape |
| Nikon Z 6III Lossless / HE / HE* | landscape | landscape |
| Nikon Z 9 HE | low_light | outdoor_urban |
| Nikon Z 9 HE* | macro_product (hardware) | outdoor_urban |
| Nikon Z f HE / HE* | card_document | landscape |
| Nikon Z5 II HE / HE* | landscape | landscape |
| Nikon Z50 II HE / HE* | macro_product | outdoor_urban |

Existing regressions remain green: D5600 hardware/card NEFs, synthetic
motherboard/slab/card/portrait/snow/studio, dark low-light, and desert rock.
New tests: `test_auto_edit_outdoor_dense_foliage_and_cityscape_not_hardware`,
`test_auto_edit_he_outdoor_scene_corpus` (local corpus, skips if absent), plus
the existing per-mode develop-clean loop now covers `outdoor_urban`.
