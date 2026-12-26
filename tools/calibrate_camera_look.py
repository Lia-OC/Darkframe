"""Compare Darkframe's default RAW render with the camera's embedded JPEG
preview (the curve in ops.CAMERA_LOOK_CURVE was fitted with this comparison).

Usage:  .venv/Scripts/python.exe tools/calibrate_camera_look.py [file.NEF ...]
"""
from __future__ import annotations

import io
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from darkframe.engine import pipeline  # noqa: E402
from darkframe.engine.rawio import load_image  # noqa: E402
from darkframe.model.adjustments import default_adjustments  # noqa: E402

DEFAULT_FILES = [
    r"C:\D5600\DSC_3471.NEF",
    r"C:\D5600\DSC_3474.NEF",
    r"C:\D5600\DSC_3476.NEF",
    r"C:\D5600\DSC_3538.NEF",
    r"C:\D5600\DSC_3540.NEF",
    r"C:\D5600\DSC_3606.NEF",
    r"qa\sample_images\DSC_3497.NEF",
    r"qa\sample_images\DSC_3500.NEF",
]


def luma(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def camera_preview(path, size=(800, 800)):
    import rawpy
    with rawpy.imread(path) as raw:
        th = raw.extract_thumb()
    if th.format != rawpy.ThumbFormat.JPEG:
        return None
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(th.data))).convert("RGB")
    img.thumbnail(size)
    return np.asarray(img, dtype=np.float32) / 255.0


def main(argv):
    files = argv[1:] or DEFAULT_FILES
    print(f"{'file':16s} {'cam mean':>9s} {'our mean':>9s} {'cam p50':>8s} {'our p50':>8s} {'cam p99':>8s} {'our p99':>8s}")
    for p in files:
        if not os.path.exists(p):
            print(f"{os.path.basename(p):16s} (missing)")
            continue
        cam = camera_preview(p)
        img = load_image(p, max_side=800)
        out = pipeline.develop(img, default_adjustments())
        if cam is None:
            continue
        out_r = cv2.resize(out, (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_AREA)
        pc = np.percentile(luma(cam), [50, 99])
        po = np.percentile(luma(out_r), [50, 99])
        print(f"{os.path.basename(p):16s} {cam.mean():9.3f} {out_r.mean():9.3f} "
              f"{pc[0]:8.3f} {po[0]:8.3f} {pc[1]:8.3f} {po[1]:8.3f}")
    print("\nCAMERA_LOOK_CURVE =", pipeline.ops.CAMERA_LOOK_CURVE)


if __name__ == "__main__":
    main(sys.argv)
