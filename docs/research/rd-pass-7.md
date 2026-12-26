# R&D pass 7 — Auto-Edit low-light/hardware fixes, GPU/CPU menu, HE/HE* NEF support

Private QA pass (2026-12-24).

## 1. Auto-Edit: low-light over-brightening and motherboard colours

### Root causes found

* **Low-light exposure target was far too high.** The low-light branch used
  `target_mid = 0.40` with a `0.62` log2 gain and forced
  `max_safe_ev = max(max_safe_ev, 0.85)` even when highlights existed. Dark
  scenes therefore received up to **+1.35 EV**, then *also* got
  `Active D-Lighting = Normal` and up to +42 Shadow Lift. The three effects
  stack in the same direction, turning night/indoor scenes grey, flat and
  noisy.
* **Generic recipes were too aggressive.** General shots were pushed to
  `Saturation +18`, `Clarity +23`, `Sharpening +4.0` and Detail USM 44 %;
  landscapes to Clarity 27 / USM 44 %. Motherboards (hardware mode) got
  `Clarity +19..23`, `Saturation +8`, `Contrast +6..12`, USM 17–31 %, and
  auto white-balance shifts (`fine_temp` ±4–8, tint ±3) driven by coloured
  desk mats / RGB lighting. On D5600 hardware NEFs this made red PCIe slots
  and anime desk mats more garish while crushing black PCB detail.

### Changes (`darkframe/engine/auto_edit.py`)

| Area | Change |
| --- | --- |
| Low-light exposure | target 0.40 → **0.28**, log2 gain 0.62 → **0.55**, per-mode cap **+0.38 EV** (mean luma < 0.07) / **+0.50 EV** otherwise; removed the forced 0.85 EV override; highlight-safe cap retained (clip_hi ≥ 1 % → ≤0.05 EV, ≥1.5 % → 0 EV). |
| Anti-stacking | Low-light gets **no ADL** when EV lift ≥0.12 EV, p05 ≥0.06 or clip_lo ≥0.06; shadow lift capped at 10 and multiplied by 0.35 whenever EV lift >0.18. |
| Low-light look | contrast 8 → **3.5**, clarity 8 → **3.5**, sharpening 1.5+1.5 → **0.8+0.8**, saturation +8 → **+3 only when muted**, softer USM gate, no levels stretch. |
| Hardware/motherboards | **No auto WB** (fine_temp/tint = 0) and **no saturation boost**; contrast 4/2, clarity 6+4·softness, sharpening 1.0+1.0·softness; black-point stretch reduced (cap 8) and shadow lift heavily damped; chroma NR capped at 28 to keep small coloured PCB parts; no negative EV darkening for clipping (Highlight Protection handles it). |
| General / landscape / portrait | Saturation cap 18 → **6** (general), Color Booster 12 → **7**, clarity/sharpening/USM lowered (~35–55 %), noise-dependent damping 1 − noise/105 with 0.30 floor. |
| Levels | Excluded for low-light; lower black-stretch caps (16 general, 10 portrait, 8 macro). |

Regression tests: `test_auto_edit_low_light_is_restrained` (synthetic night
scene: EV ≤ 0.50, no ADL, no shadow fill, low clarity/contrast, NR ≥10),
hardware assertions in `test_auto_edit_hardware_detection_slab_card_and_portrait`
(no WB, no sat, contrast ≤4, clarity ≤10, USM ≤20), and extended D5600
hardware assertions.

Observed effect on the D5600 hardware corpus (`propose_edits`, 720 px):

| File | Before pass 7 | After pass 7 |
| --- | --- | --- |
| DSC_3108 (liquid cooler) | EV +0.28, WB Temp +8/Tint +3, Clarity 19, Sat +8, USM 22 % | EV +0.28, Clarity 6, Sharpening 1.0 (no WB/sat/USM) |
| DSC_3471 (PC interior, ISO 5600) | WB Temp +5/Tint +3, Shadow 17, Clarity 8, Sat +8, NR L39/C50 | Contrast 2, NR L39/**C28** (no WB/sat/shadow) |
| DSC_3538/3540 (EVGA motherboard) | EV −0.10, ADL Normal, HL 48, Clarity 10, Sat +8, USM 12 % | no negative EV, HL 46, Contrast 2, Clarity 2–3, NR C28 |
| Dimmed DSC_3108 (simulated low light) | EV +1.35, ADL Normal, Sat +8; mean 0.098 → 0.26 | EV +0.50, no ADL/sat/shadow; mean 0.098 → 0.124 |

## 2. GPU / CPU settings menu

* New top-level **Options** menu in the menu bar:
  * **Use GPU Acceleration (Auto)** — GPU when available, CPU fallback.
  * **Use CPU Only** — disables the GPU engine.
  * **Options…** (Preferences) still opens the full dialog.
* Preferences ▸ Graphics Acceleration now has explicit **GPU acceleration /
  CPU only** radio buttons instead of a checkbox that was disabled when no
  GPU was detected.
* Both views persist `use_gpu` in QSettings, clear the preview render cache and
  refresh the current frame when changed; the status-bar pill reports the
  effective backend. `DARKFRAME_GPU=0` remains a process-wide kill switch.
* Tested by `test_gpu_cpu_options_menu` (offscreen UI) and the existing
  preferences test (`gpu_status_lbl`, `values()["use_gpu"]`).

## 3. High Efficiency (HE / HE*) and Lossless Compressed NEF

### Public samples downloaded (CC0)

Source: RevelRaw sample RAW files release **v2** (CC0, 2026-12-19),
`https://github.com/tellodaniel/revelraw-sample-raw-files/releases/tag/v2`.
All three are the same NIKON Z 8 scene/recipe, 8280 × 5520, 14-bit RGGB:

| File | Size (bytes) | SHA-256 | Compression (MakerNote 0x51) | Raw strip |
| --- | ---: | --- | --- | --- |
| `Nikon-Z8-HE.NEF` | 24,384,512 | `82df041542b8d328738443bb5ff3373b396e406ecc8cbe7dc3b35252790c53e7` | code **13 = HE** | offset 7,245,312; 17,139,200 B |
| `Nikon-Z8-HE-Star.NEF` | 35,744,768 | `ea8b093cd11c946c5eeb501b775859e8e617ce1d79577abc41b233c339e4004c` | code **14 = HE\*** | offset 7,179,264; 28,565,504 B |
| `Nikon-Z8-Lossless.NEF` | 60,842,580 | `c13a8675294456b9c979e6c1e556951654f35377b2870af2874bfb556f21ce40` | code **3 = Lossless compressed** | offset 7,134,208; 53,708,372 B |

Independent `ticoraw inspect --json` confirms the same codes, strip sizes,
black levels `[1008, 1008, 1008, 1008]`, 4 components × 4140×2760, 87 slices,
1380 precincts, 25 bands.

### HE/HE* format notes

* NEF compression code is stored in MakerNote tag 0x0051 (bytes 10–11,
  little-endian): **3** = lossless compressed, **13** = HE, **14** = HE\*
  (15 is also handled as a TicoRAW variant).
* Lossless compressed NEFs use the standard Nikon lossless bitstream that
  LibRaw/rawpy decodes directly.
* HE/HE\* streams are JPEG XS / TicoRAW data. They can be decoded with the
  independent open-source `ticoraw` CLI, which writes a DNG for rawpy.
* Metadata mapping observed on the public Z8 samples (MakerNote type-3,
  `"Nikon\0"` header, embedded TIFF with offsets relative to MakerNote+10):
  * `0x0051` — 24-byte compression info; bytes 0–7 ASCII `01020501`, bytes
    8–9 zero, **bytes 10–11 little-endian compression code** (3/13/14),
    bytes 12–15/16–19 variant fields.
  * `0x0096` — 46-byte lossless decode table `F0 00 08 ... 22 00 ...`
    (present only in lossless NEF).
  * `0x0045` — recommended crop (x=12, y=8, w=8256, h=5504 in these files).
  * `0x003D` black levels, `0x000C` WB multipliers.
  * Parallel tag `0x00A7` had 5 = lossless, 6 = HE\*, 7 = HE (menu setting;
    the decoder uses 0x0051, not 0x00A7).
  * Raw SubIFD: `PhotometricInterpretation = 32803` (CFA), TIFF `Compression`
    stays `34713`, `StripOffsets`/`StripByteCounts` point to the TicoRAW
    codestream.

### What rawpy/LibRaw does today

`rawpy 0.28.0` / LibRaw `0.22.2` (the local QA build) **cannot decode HE/HE\***:
both raise `LibRaw error: Unsupported file format or not RAW file`. The
lossless compressed file opens normally. LibRaw added an HE/HE\* decoder in
later development snapshots, not in the pinned release, so Darkframe uses
the optional `ticoraw` decoder described below for these files.

### Darkframe implementation: optional `ticoraw` decoder

* `darkframe/engine/rawio.py` now parses MakerNote tag 0x0051 directly (mmap,
  IFD0 → ExifIFD → type-3 MakerNote; endian-safe, never throws on ordinary
  files). Codes **13/14/15** trigger HE handling before rawpy opens the file.
* If the local optional CLI **`ticoraw`** is available (Apache-2.0,
  `cargo install --locked ticoraw-cli`, v0.3.0; a TicoRAW/JPEG XS
  decoder verified bit-exact against Adobe), Darkframe runs:
  `ticoraw decode <file.NEF> -o <cached DNG>` (local subprocess, no network,
  `CREATE_NO_WINDOW`) and hands the resulting DNG to rawpy for the normal
  linear preview/demosaic pipeline.
  * Cache: `%LOCALAPPDATA%\Darkframe\he_cache\<name>-<sha1(path,mtime,size)>.dng`,
    atomic replace, pruned to 16 files / 1.5 GB. Original NEF metadata/EXIF is
    still read from the NEF, not the DNG.
  * Lookup order: `DARKFRAME_TICORAW` env var → `PATH` → `%USERPROFILE%\.cargo\bin\ticoraw.exe`
    → next to the executable / `_MEIPASS` / repo `tools` + `tools\bin`.
  * If `ticoraw` is absent: clear `LoadError` explaining the install command.
* Validation on the three Z8 samples (source tree):
  * all three load via `rawio.load_image(..., max_side=720)`, `is_raw=True`,
    480×720 preview; `make=NIKON CORPORATION`, `model=NIKON Z 8`, ISO 64,
    lens `NIKKOR Z 14-24mm f/2.8 S`.
  * displayed preview mean: HE 0.1645, HE\* 0.1751, Lossless 0.1730 (same
    scene; differences reflect compression quality/metadata rounding).
  * conversion timing on this machine: ~321 ms per HE/HE\* NEF (decode
    168–175 ms, DNG encode ~100 ms, write ~45 ms); cached DNG ~52–54 MB.
  * first load ~3.0 s on first conversion (~2.5 s once the DNG is cached —
    rawpy decode dominates), rawpy cannot open the original HE/HE\* NEFs
    (verified before/after).
  * scripted QA session (`python -m darkframe.app --folder <scratch HE folder>
    --screenshot …`) exits 0 and displays the HE NEF in the viewer/filmstrip.
* Licence/build note: `ticoraw` is an independent Apache-2.0 project.
  Darkframe invokes it only when installed locally and does not commit or bundle
  the binary in git.

## Sources

* RevelRaw CC0 sample RAW files v2:
  `https://github.com/tellodaniel/revelraw-sample-raw-files/releases/tag/v2`
* `ticoraw` (TicoRAW decoder, docs/FORMAT.md, CLI):
  `https://github.com/lukaj99/ticoraw`
* LibRaw PR #826 (HE/HE\* decoder work), darktable PR #22743, dnglab PR #835
  (cited by `ticoraw` docs/FORMAT.md).
