# Darkframe third-party notices

Darkframe itself is licensed under the GNU General Public License v3.0 or later
(see `LICENSE`).

This repository contains Darkframe's own source code only; third-party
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
- **ticoraw** (optional external HE/HE* NEF decoder; not bundled in this
  repository) — independent open-source TicoRAW/JPEG XS decoder by its
  respective authors, distributed under Apache-2.0. See the upstream project
  for the license text and notices; intoPIX TicoRAW/JPEG XS patent and
  licensing terms may apply to use of that decoder.

See each Python package's `.dist-info/licenses` directory (or the corresponding
package metadata) for the full license texts shipped by the packagers.
