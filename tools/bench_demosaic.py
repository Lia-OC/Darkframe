#!/usr/bin/env python3
"""Benchmark RAW demosaic algorithms available in the installed LibRaw/rawpy build.

Usage:
    python tools/bench_demosaic.py [--nef PATH] [--half] [--demosaic ahd,dcb,...]

For each supported algorithm it reports full decode time (through
``rawio.load_image`` with the project's highlight reconstruction) plus image
quality proxies computed on the linear decoded RGB:

* ``lap_var``      — Laplacian variance of luminance (fine-detail energy)
* ``chroma_hp``    — high-pass energy of chroma (false-colour / chroma noise proxy)
* ``grad_corr``    — correlation of luminance gradients with the camera JPEG
* ``luma_corr``    — correlation of luminance with the camera JPEG

The camera JPEG is extracted from the NEF embedded preview and resized to the
decoded frame for correlation.  Use the same NEF/conditions when comparing
runs; absolute timings depend on machine load.  This harness produced the
numbers in docs/research/demosaicing.md.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from darkframe.engine import rawio  # noqa: E402

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def camera_jpeg_luma(path: str, shape: tuple[int, int]) -> np.ndarray | None:
    try:
        import rawpy
        with rawpy.imread(path) as raw:
            thumb = raw.extract_thumb()
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(thumb.data))).convert("RGB")
        im = im.resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32).reshape(shape[0], shape[1], 3) @ LUMA / 255.0
    except Exception:
        return None


def metrics(rgb: np.ndarray, cam_l: np.ndarray | None) -> dict:
    l = rgb @ LUMA
    lap = float(cv2.Laplacian(l, cv2.CV_32F, ksize=3).var())
    # chroma = channels minus luma; high-pass energy via Laplacian
    chroma = rgb - l[..., None]
    chp = float(sum(cv2.Laplacian(chroma[..., c], cv2.CV_32F, ksize=3).var() for c in range(3)) / 3.0)
    out = {"lap_var": lap, "chroma_hp": chp}
    if cam_l is not None and cam_l.shape == l.shape:
        gx = cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)
        cgx = cv2.Sobel(cam_l, cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(cam_l, cv2.CV_32F, 0, 1, ksize=3)
        gm, cgm = np.hypot(gx, gy), np.hypot(cgx, cgy)
        out["grad_corr"] = float(np.corrcoef(gm.ravel(), cgm.ravel())[0, 1])
        out["luma_corr"] = float(np.corrcoef(l.ravel(), cam_l.ravel())[0, 1])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef", default=os.path.join("qa", "sample_images", "DSC_3497.NEF"))
    ap.add_argument("--half", action="store_true", help="use half-size decode (fast preview path)")
    ap.add_argument("--demosaic", default="ahd,dcb,dht,ppg,aahd,vng,linear")
    args = ap.parse_args()
    if not os.path.exists(args.nef):
        print(f"NEF not found: {args.nef}", file=sys.stderr)
        return 2
    max_side = 1600 if args.half else None
    first = None
    for key in [k.strip() for k in args.demosaic.split(",") if k.strip()]:
        try:
            rawio.resolve_demosaic(key)
        except Exception as exc:
            print(f"{key:7s} unsupported: {exc}")
            continue
        t0 = time.perf_counter()
        img = rawio.load_image(args.nef, max_side=max_side, demosaic=key)
        dt = (time.perf_counter() - t0) * 1000.0
        if first is None:
            first = img.rgb.shape[:2]
            cam_l = camera_jpeg_luma(args.nef, first)
        m = metrics(img.rgb, cam_l)
        extra = (f"grad_corr {m['grad_corr']:.4f} luma_corr {m['luma_corr']:.4f}"
                 if "grad_corr" in m else "")
        print(f"{key:7s} {dt:7.0f} ms  lap_var {m['lap_var']:.4e}  "
              f"chroma_hp {m['chroma_hp']:.4e}  {extra}")
        del img
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
