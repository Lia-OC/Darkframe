# Bundled neural denoise models

These ONNX models power the optional **AI Denoise** toggle in the Auto-Edit
(Smart Enhance) tab. They run fully offline via ONNX Runtime (DirectML/CUDA/CPU)
or the OpenCV DNN CPU fallback. No model is downloaded at runtime.

## NAFNet width-32 — `nafnet_sidd_width32.onnx`

- **Credit:** NAFNet width-32, Megvii Research (Liangyu Chen, Xiaojie Chu,
  Xiangyu Zhang, Jian Sun), *Simple Baselines for Image Restoration* (ECCV 2022).
- **License:** MIT (code and weights); training data SIDD (MIT).
  See `LICENSE-NAFNet.txt` (includes the upstream MIT notice and BasicSR
  Apache-2.0 notice).
- **Provenance:** compact FP16-storage / FP32-inference conversion of the
  official darktable-ai `denoise-nafnet` model package (which is itself a
  conversion of the official NAFNet-SIDD-width32 checkpoint). Verified against
  the official darktable-ai ONNX model on D5600 crops: max absolute difference
  3.4e-4, identical tiling and preprocessing.
- **Input / output:** float32 RGB `[1, 3, 768, 768]`, `[0, 1]` display-referred
  sRGB; static tile 768x768, 64 px mirror-pad overlap.
- **SHA-256:** `d6e3fa110adf9df27b3aae29c1dbecaf2943ff22d0f4c66dc78fe2fe04270390`

## NIND UNet — `nind_unet.onnx`

- **Credit:** NIND UNet, Benoit Brummer (UCLouvain), *Natural Image Noise
  Dataset* (CVPR Workshops 2019); training pairs from Wikimedia Commons.
- **License:** GPL-3.0 (code and model weights). See
  `LICENSE-NIND-GPL-3.0.txt` (the Darkframe GPL-3.0-or-later license text).
- **Provenance:** official darktable-ai `denoise-nind` release package
  (`release-5.8.0`), itself an ONNX export of the nind-denoise UNet model.
- **Input / output:** float32 RGB `[1, 3, 768, 768]`, `[0, 1]` display-referred
  sRGB; static tile 768x768, 64 px mirror-pad overlap.
- **SHA-256:** `5d615c5026a3c579455b9082f72b91e109adb54f4125b5b5cde45983bd6776b2`

## Runtime

ONNX Runtime (MIT; DirectML execution provider on Windows, CPU fallback) or
OpenCV DNN (existing dependency, CPU only). Auto-Edit blends the model output
with the original pixels at 50 % by default and falls back to classical noise
reduction if a model or runtime is unavailable.
