"""Multi-Frame Merge: Noise Reduction stack, 2× Super-Resolution, and HDR Exposure Fusion.

Streams frames sequentially to keep peak RAM bounded even on 24 MP+ RAW stacks:
each frame is decoded, aligned against the reference frame, stored in compact
16-bit integer form (zero precision loss vs 16-bit TIFF output), and the source
buffer is freed immediately.  Noise-reduction & 2× super-resolution stacks are
fused in 256-row strips without allocating a full-image 4D float32 stack.
"""
from __future__ import annotations

import os
import threading
from typing import Callable, Iterable

import cv2
import numpy as np
import tifffile

from ..model import sidecar as SC
from . import exifcopy, icc, ops, pipeline
from .rawio import LoadError, load_image, read_metadata

MERGE_MODES = [
    ("noise_reduction", "Noise Reduction Stack"),
    ("super_res", "2× Super-Resolution"),
    ("hdr", "HDR Exposure Fusion"),
]


class MergeError(Exception):
    pass


def _f32_to_u16(rgb: np.ndarray) -> np.ndarray:
    return np.clip(rgb * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)


def _align_to_ref(ref_g_proxy: np.ndarray, ref_shape: tuple[int, int],
                  mov_rgb: np.ndarray, out_scale: float = 1.0) -> np.ndarray:
    """Align `mov_rgb` onto `ref_shape` using downscaled ECC affine with phase-correlation fallback."""
    h, w = ref_shape
    if mov_rgb.shape[:2] != (h, w):
        mov_rgb = cv2.resize(mov_rgb, (w, h), interpolation=cv2.INTER_CUBIC)

    ph, pw = ref_g_proxy.shape[:2]
    mov_g = ops.luma(cv2.resize(mov_rgb, (pw, ph), interpolation=cv2.INTER_AREA))

    warp = np.eye(2, 3, dtype=np.float32)
    aligned = False
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        _cc, warp = cv2.findTransformECC(
            ref_g_proxy, mov_g, warp, cv2.MOTION_AFFINE, criteria, inputMask=None, gaussFiltSize=5
        )
        det = float(warp[0, 0] * warp[1, 1] - warp[0, 1] * warp[1, 0])
        max_shift = max(pw, ph) * 0.25
        if 0.75 <= det <= 1.35 and abs(warp[0, 2]) <= max_shift and abs(warp[1, 2]) <= max_shift:
            aligned = True
        else:
            warp = np.eye(2, 3, dtype=np.float32)
    except cv2.error:
        warp = np.eye(2, 3, dtype=np.float32)

    if not aligned:
        try:
            win = cv2.createHanningWindow((pw, ph), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(mov_g * win, ref_g_proxy * win)
            if resp > 0.05 and abs(dx) <= pw * 0.25 and abs(dy) <= ph * 0.25:
                warp = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        except cv2.error:
            warp = np.eye(2, 3, dtype=np.float32)

    full_warp = warp.copy()
    if abs(out_scale - 1.0) > 1e-4:
        tw, th = int(round(w * out_scale)), int(round(h * out_scale))
        sx = tw / float(pw)
        sy = th / float(ph)
    else:
        tw, th = w, h
        sx = w / float(pw)
        sy = h / float(ph)
    # Exact homogeneous rescaling S @ M_proxy @ S^-1 for anisotropic proxy rounding
    full_warp[0, 1] *= sx / sy
    full_warp[1, 0] *= sy / sx
    full_warp[0, 2] *= sx
    full_warp[1, 2] *= sy
    if abs(out_scale - 1.0) > 1e-4:
        mov_up = cv2.resize(mov_rgb, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        out = cv2.warpAffine(
            mov_up, full_warp, (tw, th),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT,
        )
    else:
        out = cv2.warpAffine(
            mov_rgb, full_warp, (w, h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT,
        )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _merge_noise_reduction_u16(frames_u16: list[np.ndarray], strip_h: int = 256) -> np.ndarray:
    """Row-strip robust stack denoiser on compact uint16 frames (low peak RAM)."""
    h, w = frames_u16[0].shape[:2]
    out = np.empty((h, w, 3), dtype=np.float32)
    inv_65535 = np.float32(1.0 / 65535.0)
    n = len(frames_u16)
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        if n == 2:
            a = frames_u16[0][y0:y1].astype(np.float32) * inv_65535
            b = frames_u16[1][y0:y1].astype(np.float32) * inv_65535
            out[y0:y1] = np.clip(0.5 * (a + b), 0.0, 1.0)
        else:
            stack = np.stack([f[y0:y1].astype(np.float32) * inv_65535 for f in frames_u16], axis=0)
            med = np.median(stack, axis=0)
            mean = stack.mean(axis=0)
            dev = np.abs(stack - med[None, ...]).max(axis=0)
            w_med = np.clip((dev - 0.04) / 0.12, 0.0, 1.0)
            out[y0:y1] = np.clip(mean * (1.0 - w_med) + med * w_med, 0.0, 1.0)
    return out


def _merge_hdr_mertens_u16(frames_u16: list[np.ndarray]) -> np.ndarray:
    """Float32 multi-resolution Mertens exposure fusion from compact uint16 aligned frames."""
    inv_65535 = np.float32(1.0 / 65535.0)
    weights: list[np.ndarray] = []
    for fu16 in frames_u16:
        f = fu16.astype(np.float32) * inv_65535
        g = ops.luma(f)
        contrast = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)) + 1e-4
        mean_c = f.mean(axis=2, keepdims=True)
        sat = np.sqrt(((f - mean_c) ** 2).mean(axis=2)) + 1e-4
        exp_w = np.exp(-0.5 * (((f - 0.5) / 0.2) ** 2)).prod(axis=2) + 1e-4
        weights.append((contrast * sat * exp_w).astype(np.float32))

    w_sum = np.sum(weights, axis=0) + 1e-8
    weights = [w / w_sum for w in weights]

    h, w_px = frames_u16[0].shape[:2]
    if min(h, w_px) < 4:
        out = np.zeros((h, w_px, 3), dtype=np.float32)
        for fu16, wm in zip(frames_u16, weights):
            out += (fu16.astype(np.float32) * inv_65535) * wm[..., None]
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    levels = max(2, min(8, int(np.floor(np.log2(max(min(h, w_px), 8)))) - 2))

    def gauss_pyr(img: np.ndarray, n: int) -> list[np.ndarray]:
        p = [img]
        for _ in range(n - 1):
            p.append(cv2.pyrDown(p[-1]))
        return p

    def lap_pyr(gp: list[np.ndarray]) -> list[np.ndarray]:
        lp = []
        for i in range(len(gp) - 1):
            up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
            lp.append(gp[i] - up)
        lp.append(gp[-1])
        return lp

    acc_pyr: list[np.ndarray] | None = None
    for fu16, wm in zip(frames_u16, weights):
        frame = fu16.astype(np.float32) * inv_65535
        gp_w = gauss_pyr(wm, levels)
        lp_f = lap_pyr(gauss_pyr(frame, levels))
        if acc_pyr is None:
            acc_pyr = [lf * gw[..., None] for lf, gw in zip(lp_f, gp_w)]
        else:
            for i in range(levels):
                acc_pyr[i] = acc_pyr[i] + lp_f[i] * gp_w[i][..., None]

    out = acc_pyr[-1]
    for i in range(levels - 2, -1, -1):
        out = cv2.pyrUp(out, dstsize=(acc_pyr[i].shape[1], acc_pyr[i].shape[0])) + acc_pyr[i]
    lo, hi = float(np.percentile(out, 0.1)), float(np.percentile(out, 99.9))
    if hi - lo > 0.2 and (lo < -0.005 or hi > 1.005):
        out = (out - min(0.0, lo)) / max(hi - min(0.0, lo), 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _load_and_develop_frame(path: str, mode: str, adj: dict | None, max_side: int | None) -> np.ndarray:
    try:
        img = load_image(path, max_side=max_side)
    except LoadError as e:
        raise MergeError(str(e))
    if adj is not None:
        use_adj = adj
    else:
        side = SC.read_sidecar(path)
        use_adj = (side or {}).get("adjustments") if mode != "hdr" else None
    return pipeline.develop(img, use_adj)


def merge_stack(paths: Iterable[str], dest_path: str, mode: str = "noise_reduction",
                adj: dict | None = None, align: bool = True,
                color_space: str = "srgb", embed_icc: bool = True,
                copy_exif: bool = True, max_side: int | None = None,
                progress_cb: Callable[[int, int], None] | None = None) -> str:
    """Merge 2+ images into a 16-bit TIFF at `dest_path`.

    Modes:
      * ``"noise_reduction"`` — align + robust stack denoising
      * ``"super_res"``       — 2× sub-pixel aligned multi-frame super-resolution
      * ``"hdr"``             — aligned Mertens exposure fusion HDR

    Returns `dest_path`.
    """
    src_paths = [str(p) for p in paths]
    if len(src_paths) < 2:
        raise MergeError("At least 2 images are required for Multi-Frame Merge.")
    if mode not in ("noise_reduction", "super_res", "hdr"):
        raise MergeError(f"Unsupported merge mode: {mode!r}")
    if color_space not in icc.COLOR_SPACES:
        raise MergeError(f"Unsupported colour space: {color_space!r}")
    def _norm_path(p: str) -> str:
        return os.path.normcase(os.path.abspath(p))
    if _norm_path(dest_path) in {_norm_path(p) for p in src_paths}:
        raise MergeError("Refusing to overwrite a source image; choose another output filename.")

    total_steps = len(src_paths) * 2 + 1
    step = 0

    def report():
        nonlocal step
        step += 1
        if progress_cb is not None:
            progress_cb(min(step, total_steps), total_steps)

    # Stream Frame 0 (reference) and build small alignment proxy immediately
    ref = _load_and_develop_frame(src_paths[0], mode, adj, max_side)
    report()
    h, w = ref.shape[:2]
    proxy_side = 800.0
    ps = min(1.0, proxy_side / max(h, w))
    pw, ph = max(32, int(round(w * ps))), max(32, int(round(h * ps)))
    ref_g_proxy = ops.luma(cv2.resize(ref, (pw, ph), interpolation=cv2.INTER_AREA))

    out_scale = 2.0 if mode == "super_res" else 1.0
    tw, th = (w * 2, h * 2) if mode == "super_res" else (w, h)
    if len(src_paths) > 64:
        raise MergeError("Too many frames in one merge (maximum 64)")
    if tw * th > 120_000_000:
        raise MergeError(
            f"Merged output would be {tw}x{th} pixels (over the 120 MP safety limit); "
            "reduce frames or merge at a smaller preview size"
        )

    aligned_u16: list[np.ndarray] = []
    if mode == "super_res":
        ref_up = cv2.resize(ref, (tw, th), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        aligned_u16.append(_f32_to_u16(ref_up))
        del ref_up
    else:
        aligned_u16.append(_f32_to_u16(ref))
    del ref
    report()

    # Stream remaining frames one at a time, aligning & compacting to uint16 immediately
    for p in src_paths[1:]:
        mov = _load_and_develop_frame(p, mode, adj, max_side)
        report()
        if mov.shape[:2] != (h, w):
            raise MergeError(
                f"Frame dimensions do not match the reference ({mov.shape[1]}x{mov.shape[0]} "
                f"vs {w}x{h}); use frames from the same camera/orientation"
            )
        if align:
            al = _align_to_ref(ref_g_proxy, (h, w), mov, out_scale=out_scale)
        elif mode == "super_res":
            al = cv2.resize(mov, (tw, th), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        else:
            al = mov if mov.shape[:2] == (h, w) else cv2.resize(mov, (w, h), interpolation=cv2.INTER_CUBIC)
        del mov
        aligned_u16.append(_f32_to_u16(al))
        del al
        report()

    if mode == "hdr":
        merged = _merge_hdr_mertens_u16(aligned_u16)
    else:
        merged = _merge_noise_reduction_u16(aligned_u16)
        if mode == "super_res":
            merged = ops.usm(merged, 0.55, 0.9, 1.0)
    aligned_u16.clear()

    if color_space != "srgb":
        merged = icc.convert(merged, color_space)
    prof = icc.profile_bytes(color_space) if embed_icc else None

    out_h, out_w = merged.shape[:2]
    arr16 = _f32_to_u16(merged)
    del merged

    meta = None
    extra = None
    if copy_exif:
        try:
            meta = read_metadata(src_paths[0], out_w, out_h)
            side0 = SC.read_sidecar(src_paths[0]) or {}
            gps0 = side0.get("gps")
            if isinstance(gps0, dict) and gps0.get("lat") is not None and gps0.get("lon") is not None:
                meta["gps_lat"] = gps0["lat"]
                meta["gps_lon"] = gps0["lon"]
                if gps0.get("alt") is not None:
                    meta["gps_alt"] = gps0["alt"]
            extra = exifcopy.tiff_extratags(meta, out_w, out_h, color_space, copy_gps=True,
                                            dpi=300, include_exif=False)
        except Exception:  # noqa: BLE001
            meta, extra = None, None

    dest_dir = os.path.dirname(os.path.abspath(dest_path)) or "."
    os.makedirs(dest_dir, exist_ok=True)
    tmp_path = os.path.join(
        dest_dir,
        f".{os.path.splitext(os.path.basename(dest_path))[0]}.{os.getpid()}.{threading.get_ident()}.tmp.tif",
    )
    try:
        tifffile.imwrite(
            tmp_path,
            arr16,
            photometric="rgb",
            compression="lzw",
            metadata=None,
            iccprofile=prof,
            resolution=(300, 300),
            resolutionunit="INCH",
            software=exifcopy.software_string() if meta is not None else None,
            datetime=exifcopy.exif_datetime(meta) if meta is not None else None,
            extratags=extra,
        )
        if meta is not None:
            try:
                exifcopy.tiff_patch_exif_ifd(tmp_path, meta, out_w, out_h, color_space, dpi=300)
            except Exception:  # noqa: BLE001
                pass
            try:
                exifcopy.tiff_patch_gps_ifd(tmp_path, meta)
            except Exception:  # noqa: BLE001
                pass
        os.replace(tmp_path, dest_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    report()
    return dest_path
