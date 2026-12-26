#!/usr/bin/env python3
"""Benchmark the noise-reduction methods on a synthetic-noise real NEF crop.

Usage:
    python tools/bench_denoise.py [--nef PATH] [--strengths 30,50,75]

If --nef is missing/unreadable a procedural synthetic texture is used instead.
Reports PSNR, luma SSIM, texture retention (Laplacian std ratio) and runtime
for every method in ``ops.apply_noise_reduction``.  This is the harness used
to tune the bilateral/NLM parameters documented in docs/research/denoising.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from darkframe.engine import ops, pipeline, rawio  # noqa: E402
from darkframe.model import adjustments as A  # noqa: E402


def ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    k, sig = (11, 11), 1.5
    ma = cv2.GaussianBlur(a, k, sig)
    mb = cv2.GaussianBlur(b, k, sig)
    sa = cv2.GaussianBlur(a * a, k, sig) - ma * ma
    sb = cv2.GaussianBlur(b * b, k, sig) - mb * mb
    sab = cv2.GaussianBlur(a * b, k, sig) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (sa + sb + c2))).mean())


def synthetic_crop(h: int = 420, w: int = 640) -> np.ndarray:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 0.25 + 0.5 * xx / (w - 1)
    img[..., 1] = 0.20 + 0.5 * yy / (h - 1)
    img[..., 2] = 0.35 + 0.2 * np.sin(xx / 30.0)
    cv2.rectangle(img, (60, 60), (200, 180), (0.85, 0.25, 0.2), -1)
    cv2.circle(img, (420, 140), 70, (0.15, 0.75, 0.3), -1)
    for i in range(0, 80, 4):
        img[250:340, 60 + i:64 + i] = [0.75, 0.7, 0.65]
        img[250:340, 60 + i + 2:64 + i + 2] = [0.35, 0.33, 0.3]
    return np.clip(img + rng.normal(0, 0.035, img.shape[:2] + (1,)).astype(np.float32), 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef", default=os.path.join("qa", "sample_images", "DSC_3497.NEF"))
    ap.add_argument("--strengths", default="30,50,75")
    args = ap.parse_args()
    crop = None
    if os.path.exists(args.nef):
        try:
            img = rawio.load_image(args.nef, max_side=1600)
            base = pipeline.develop(img, A.default_adjustments())
            h, w = base.shape[:2]
            crop = base[int(h * 0.18):int(h * 0.18) + 420, int(w * 0.32):int(w * 0.32) + 640].copy()
        except Exception as exc:  # pragma: no cover - optional harness
            print(f"(NEF crop unavailable: {exc})")
    if crop is None or crop.shape[0] < 420 or crop.shape[1] < 640:
        print("using synthetic test crop")
        crop = synthetic_crop()
    lgt = crop @ ops.LUMA
    ctx = {"radius_scale": 1.0}
    for lum in [int(x) for x in args.strengths.split(",")]:
        rng = np.random.default_rng(5)
        sig = 0.02 + 0.045 * (lum / 100.0)
        noisy = np.clip(crop + rng.normal(0, sig, crop.shape[:2] + (1,)).astype(np.float32)
                        + rng.normal(0, sig * 0.4, crop.shape).astype(np.float32), 0, 1)
        print(f"--- luminance {lum} (noise sigma {sig:.3f}) noisy PSNR "
              f"{10 * np.log10(1 / np.mean((noisy - crop) ** 2)):.2f}")
        for meth in ("faster", "better", "camera_compatible", "better2013"):
            t0 = time.perf_counter()
            out = ops.apply_noise_reduction(noisy, {"luminance": lum, "color": 0, "method": meth}, ctx)
            dt = (time.perf_counter() - t0) * 1000
            lo = out @ ops.LUMA
            psnr = 10 * np.log10(1 / np.mean((out - crop) ** 2))
            tex = float(cv2.Laplacian(lo, cv2.CV_32F, ksize=3).std()
                        / max(cv2.Laplacian(lgt, cv2.CV_32F, ksize=3).std(), 1e-6))
            print(f"  {meth:18s} PSNR {psnr:5.2f} SSIM {ssim_luma(lgt, lo):.4f} "
                  f"tex {tex:.3f} {dt:5.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
