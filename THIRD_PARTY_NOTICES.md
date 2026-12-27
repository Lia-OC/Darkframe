# Darkframe third-party notices

Darkframe itself is licensed under the GNU General Public License v3.0 or later
(see `LICENSE`).

This repository contains Darkframe's own source code plus two small bundled
ONNX denoise models under `darkframe/assets/models/` (see below); third-party
dependencies are installed separately (or bundled in optional frozen builds)
under their own licenses.  No Nikon or other proprietary code, SDK, firmware
or decompiled binaries are included.  The following components are used:

- **PySide6 / Qt** — LGPL-3.0 (and commercial); see Qt/PySide6 license files.
- **rawpy / LibRaw** — LibRaw LGPL-2.1 / CDDL; rawpy MIT.
- **NumPy** — BSD-3-Clause.
- **OpenCV (opencv-python-headless)** — Apache-2.0.
- **Pillow** — HPND (PIL Software License).
- **pillow-heif / libheif** — BSD-3-Clause / LGPL-3.0.
- **tifffile / imagecodecs** — BSD-3-Clause; imagecodecs wheels bundle codec libraries under their own licenses.
- **CuPy / CUDA runtime (optional GPU builds)** — MIT / NVIDIA CUDA EULA.
- **PyTorch (optional AMD/Intel/Apple GPU backend)** — BSD-3-Clause; vendor runtime packages carry their own licenses.
- **ONNX Runtime / DirectML (optional neural denoise inference)** — MIT;
  DirectML is a Microsoft component distributed with the onnxruntime-directml
  wheel under its own license.
- **NAFNet width-32** (`darkframe/assets/models/nafnet_sidd_width32.onnx`) —
  MIT License, Copyright (c) 2022 megvii-model / Megvii Research; trained on
  the SIDD dataset (MIT). The bundled file is the FP16-storage/FP32-inference
  compact conversion derived from the official darktable-ai `denoise-nafnet`
  model package (which includes BasicSR Apache-2.0 notices). Full notice text:
  `darkframe/assets/models/LICENSE-NAFNet.txt`.
- **NIND UNet** (`darkframe/assets/models/nind_unet.onnx`) — GPL-3.0,
  Copyright Benoit Brummer (UCLouvain), Natural Image Noise Dataset; model
  weights and code from the nind-denoise project, converted to ONNX in the
  official darktable-ai `denoise-nind` release package. Full GPL-3.0 text:
  `darkframe/assets/models/LICENSE-NIND-GPL-3.0.txt`.
- **ticoraw** (optional external HE/HE* NEF decoder; not bundled in this
  repository) — independent open-source TicoRAW/JPEG XS decoder by its
  respective authors, distributed under Apache-2.0. See the upstream project
  for the license text and notices; intoPIX TicoRAW/JPEG XS patent and
  licensing terms may apply to use of that decoder.

See each Python package's `.dist-info/licenses` directory (or the corresponding
package metadata) for the full license texts shipped by the packagers.
