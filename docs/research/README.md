# Darkframe — Research Knowledge Base

This directory records the R&D work behind Darkframe's image pipeline: the
papers, documentation and open-source implementations studied, the algorithms
evaluated, what was adopted or rejected, and the measured evidence for each
decision.

## Layout

| Directory | Contents |
| --- | --- |
| `docs/research/` | Literature reviews, technique evaluations, research backlog |
| `docs/research/*.md` | One topic per file: demosaicing, highlights, denoising, sharpening, tone/colour, performance, GPU acceleration, per-pass QA notes (`rd-pass-4.md` … `rd-pass-12.md`) |
| `docs/algorithms/` | Implemented algorithms with their mathematics and tuning constants |
| `docs/architecture/` | Pipeline/caching/memory architecture notes |
| `docs/performance/` | Benchmark methodology and baseline numbers |
| `docs/quality-assurance/` | Golden-image regression, image-quality metrics, test strategy |

## Template for a technique note

For every technique investigated we record:

1. Source (paper, documentation, implementation) and link.
2. Problem it addresses.
3. How it works (and the mathematics where relevant).
4. Advantages and limitations.
5. Applicability to Darkframe.
6. Implementation complexity (low / medium / high).
7. Expected image-quality or performance benefit.
8. Experimental results after prototyping/implementation.
9. Decision: adopted / rejected / backlog, with reason.

`backlog.md` holds ideas that scored well but are not yet implemented.

## Ground rules

- **Independent implementation**: Open-source projects (LibRaw, darktable,
  RawTherapee, RawSpeed, dcraw) are studied for algorithms and engineering
  practice only; no code is copied. Interoperability notes (for example NEF
  MakerNote tag mapping) were derived only from publicly available CC0 sample
  files and public documentation; no Nikon source code, SDK or decompiled
  binaries were used. Raw decoding is performed by LibRaw
  through `rawpy` (LGPL-2.1 / CDDL, used as a library). HE/HE\* NEFs
  (TicoRAW/JPEG XS, absent from LibRaw 0.22) may be converted through the
  optional locally-installed `ticoraw` CLI (Apache-2.0) to a DNG that
  rawpy then reads; see `rd-pass-7.md`.
- **Evidence over intuition**: image-processing changes are benchmarked with
  objective metrics (PSNR, SSIM, ΔE, acutance, noise/texture retention, latency,
  peak RAM) and checked visually on real NEF frames plus synthetic references
  before being enabled by default.
- **No regression without a measurement**: deterministic golden renders
  (scratch harness documented in `docs/quality-assurance/golden-regression.md`)
  catch unintended pixel changes; the shipped regression suite lives in `tests/`.

## Reference RAW corpus used for measurements

| File | Camera | Notes |
| --- | --- | --- |
| `qa/sample_images/DSC_3497.NEF` | Nikon D5600, 24 MP | default sample, no clipped highlights |
| `qa/sample_images/DSC_3500.NEF` | Nikon D5600 | low-key frame |
| `C:/D5600/DSC_3474.NEF` | Nikon D5600, ISO 3200 | ~4.5 % clipped highlights, night scene |
| `C:/D5600/DSC_3113.NEF` | Nikon D5600 | bright outdoors, ~0.4 % clipped |
| `C:/D5600/DSC_3538.NEF` | Nikon D5600 | detailed PCB / low ISO, used for demosaic & texture tests |

The camera JPEG extracted from each NEF's embedded preview is used as the
reference for the default "camera look" comparison; it is not a ground truth
for RAW fidelity, only for matching the camera's rendering intent.
