"""GPU implementation of the 13-stage develop pipeline (CuPy/CUDA or PyTorch).

Mirrors :func:`darkframe.engine.pipeline.develop` stage by stage.  Hot stages run on
the GPU with the frame kept in device memory; stages that need CPU-only code
(lens geometry, retouch brushes, portrait face work, LCH, NLM denoise) are
executed through a transparent CPU round-trip when active and skipped entirely
when they are no-ops.  Any GPU error propagates to ``pipeline.develop`` which
falls back to the CPU path.

The same stage code runs on the CuPy and PyTorch backends; ``gpu.array_module``
returns the active array module (CuPy or :mod:`torch_compat`) and ``gpu_ops``
imports it once the probe has chosen a vendor runtime.
"""
from __future__ import annotations

import math

import numpy as np

from . import gpu
from . import ops


def _numel(x) -> int:
    return int(x.numel()) if hasattr(x, "numel") else int(x.size)


def _lens_active(lens: dict) -> bool:
    return (abs(float(lens.get("distortion", 0.0))) > 1e-4
            or bool(lens.get("fisheye"))
            or lens.get("auto_distortion", "off") != "off"
            or abs(float(lens.get("lateral_ca", 0.0))) > 1e-4
            or abs(float(lens.get("vignette", 0.0))) > 1e-4
            or abs(float(lens.get("pf_flare", 0.0))) > 1e-4
            or abs(float(lens.get("axial_ca", 0.0))) > 1e-4
            or abs(float(lens.get("diffraction", 0.0))) > 1e-4)


def _geometry_active(geom: dict) -> bool:
    return (int(geom.get("rotation", 0)) % 360 != 0
            or bool(geom.get("flip_h")) or bool(geom.get("flip_v"))
            or abs(float(geom.get("straighten", 0.0))) > 1e-4
            or abs(float(geom.get("perspective_h", 0.0))) > 1e-4
            or abs(float(geom.get("perspective_v", 0.0))) > 1e-4
            or geom.get("crop") is not None)


def _nr_active(nr: dict) -> bool:
    if str(nr.get("ai_model", "") or "").strip().lower() in ("nafnet", "nind"):
        try:
            if float(nr.get("ai_blend", 50.0)) > 1e-4:
                return True
        except (TypeError, ValueError):
            pass
    return any(abs(float(nr.get(k, 0.0))) > 1e-4
               for k in ("luminance", "color", "sharpness", "edge", "astro", "moire"))


def _portrait_active(port: dict) -> bool:
    red = port.get("red_eye") or {}
    bal = port.get("balance") or {}
    return (bool(red.get("auto")) or bool(red.get("regions"))
            or port.get("skin_softening", "off") != "off"
            or abs(float(bal.get("brightness", 0.0))) > 1e-4
            or abs(float(bal.get("hue", 0.0))) > 1e-4)


def _sharpness_active(sharp: dict) -> bool:
    mode = sharp.get("mode", "sharpening")
    if mode == "off":
        return False
    if mode == "sharpening":
        return abs(float(sharp.get("amount", 0.0))) > 1e-4
    if mode == "unsharp":
        if abs(float(sharp.get("amount", 0.0))) <= 1e-4 or float(sharp.get("radius", 1.0)) <= 0:
            return False
        return any(float(v) > 0 for v in (sharp.get("channels") or {"rgb": 100.0}).values())
    return True


def _post_s10_stages(disp, adj: dict, on, ctx: dict, cp, G):
    """Stages 11-13: retouch, portrait, detail (shared by normal and s10-cache paths)."""
    # 11. Retouch spots / control points
    if on("retouch"):
        rt = adj["retouch"]
        spots = rt.get("spots") or []
        cps = rt.get("control_points") or []
        if spots or cps:
            arr = cp.asnumpy(disp)
            if spots:
                arr = ops.apply_spots(arr, spots)
            if cps:
                arr = ops.apply_control_points(arr, cps)
            disp = cp.asarray(arr, dtype=cp.float32)

    # 12. Portrait
    if on("portrait") and _portrait_active(adj["portrait"]):
        port = adj["portrait"]
        def _port(a):
            red = port.get("red_eye") or {}
            if red.get("auto") or red.get("regions"):
                a = ops.apply_red_eye(a, red)
            a = ops.apply_skin_softening(a, port.get("skin_softening", "off"), ctx)
            a = ops.apply_portrait_balance(a, port.get("balance") or {})
            return a
        disp = cp.asarray(_port(cp.asnumpy(disp)), dtype=cp.float32)

    # 13. Detail: noise reduction, sharpening
    if on("noise_reduction") and _nr_active(adj["noise_reduction"]):
        nr = adj["noise_reduction"]
        res = G.apply_noise_reduction(disp, nr, ctx)
        if res is None:
            res = cp.asarray(ops.apply_noise_reduction(cp.asnumpy(disp), nr, ctx), dtype=cp.float32)
        disp = res
    if on("sharpness") and _sharpness_active(adj["sharpness"]):
        disp = G.apply_sharpness(disp, adj["sharpness"], ctx)
    return disp


def develop_gpu(image, adj: dict, dust_ref=None, stage_cache=None, ctx=None, info=None) -> np.ndarray:
    from . import pipeline
    cp = gpu.array_module()
    if cp is None:
        raise RuntimeError("GPU backend is not available")
    from . import gpu_ops as G
    if not G._bind_backend():
        raise RuntimeError("GPU array module is not available")
    is_torch = gpu.backend_name() == "torch"

    if ctx is None:
        ctx = pipeline._ctx(image.rgb, image, dust_ref)
    if info is not None:
        info["backend"] = "GPU"
        info["gpu_device"] = gpu.device_name()
        info["gpu_backend"] = gpu.backend_label()

    en = adj.get("enabled", {})
    on = lambda k: bool(en.get(k, True))

    s5_key = s10_key = None
    if stage_cache is not None:
        stage_cache.bind_backend("GPU")
        s5_key, s10_key = pipeline._stage_keys(image, adj, dust_ref)
        cached_s10 = stage_cache.get_s10(s10_key)
        if cached_s10 is not None:
            if info is not None:
                info["cache"] = "s10"
            disp = cp.asarray(cached_s10, dtype=cp.float32)
            if ctx is None:
                ctx = pipeline._ctx(image.rgb, image, dust_ref)
            disp = _post_s10_stages(disp, adj, on, ctx, cp, G)
            out = np.ascontiguousarray(cp.asnumpy(cp.clip(disp, 0.0, 1.0)), dtype=np.float32)
            del disp
            return out

    # --- CPU-side cheap metadata/WB setup (same logic as CPU develop) ---
    rgb_np = image.rgb
    wb = adj["white_balance"]
    base_temp = pipeline._base_temp(image)
    mode = wb.get("mode", "camera")
    sample = None
    wb_eval = wb
    if on("white_balance") and mode == "gray_point" and wb.get("gray_point") is not None:
        sample = np.clip(rgb_np, 0.0, 4.0)
        if sample.shape[0] > 400:
            step = sample.shape[0] // 400
            sample = sample[::step, ::step]
        if on("geometry"):
            gp = wb["gray_point"]
            ix, iy = pipeline._inv_geometry_point(gp[0], gp[1], adj["geometry"],
                                                  img_w=rgb_np.shape[1], img_h=rgb_np.shape[0])
            wb_eval = {**wb, "gray_point": [ix, iy]}
    M_wb = None
    if on("white_balance"):
        M_wb = ops.white_balance_matrix(wb_eval, base_temp, sample_rgb=sample,
                                        linear_rgb=rgb_np, auto_estimate=True)

    disp = None
    headroom = None
    cached_s5 = stage_cache.get_s5(s5_key) if (stage_cache is not None and s5_key is not None) else None
    if cached_s5 is not None:
        if info is not None:
            info["cache"] = "s5"
        disp_np, hr_np = cached_s5
        disp = cp.asarray(disp_np, dtype=cp.float32)
        headroom = cp.asarray(hr_np, dtype=cp.float32) if hr_np is not None else None
        if on("picture_control") or True:
            # stages 6-10 still run below
            pass
    else:
        if stage_cache is not None:
            stage_cache.record_miss()
        rgb = cp.asarray(rgb_np, dtype=cp.float32)
        # 1-2. linear-light
        if on("white_balance") and M_wb is not None:
            rgb = G.apply_white_balance_matrix(rgb, M_wb)
        if on("exposure"):
            rgb = G.apply_exposure(rgb, float(adj["exposure"].get("ev", 0.0)))
        # 3. display encoding + camera look
        disp = G.linear_to_srgb_extended(rgb)
        del rgb
        pc_hl_need = on("picture_control") and float(adj["picture_control"].get("highlight", 0.0)) < -1e-4
        lc_hl_need = on("light_color") and float(adj["light_color"].get("highlight", 0.0)) > 1e-4
        want_headroom = (stage_cache is not None) or pc_hl_need or lc_hl_need
        headroom = None
        if getattr(image, "is_raw", False):
            if want_headroom:
                disp, headroom = G.camera_look_tone(disp, return_headroom=True)
            else:
                disp = G.camera_look_tone(disp, return_headroom=False)
        elif want_headroom and _numel(disp) and float(disp.max()) > 1.0 + 1e-5:
            headroom = cp.maximum(disp - 1.0, 0.0)
        # 4. Active D-Lighting
        if on("active_dlighting"):
            disp = G.apply_adl(disp, adj.get("active_dlighting", "off"))
        # 5. Picture Control
        if on("picture_control"):
            pc_adj = adj["picture_control"]
            pc_in = disp
            if headroom is not None and float(pc_adj.get("highlight", 0.0)) < -1e-4:
                pc_in = disp + headroom
            res = G.apply_picture_control(pc_in, pc_adj, ctx)
            if res is None:
                res = cp.asarray(ops.apply_picture_control(cp.asnumpy(pc_in), pc_adj, ctx), dtype=cp.float32)
            disp = res
        else:
            disp = cp.clip(disp, 0.0, 1.0)
        if stage_cache is not None and s5_key is not None and stage_cache._can_store(disp):
            hr_cpu = None
            if headroom is not None and float(headroom.max()) > 1e-5:
                hr_cpu = cp.asnumpy(headroom)
            stage_cache.put_s5(s5_key, cp.asnumpy(disp), hr_cpu)

    # 6. Levels & Curves / LCH
    if on("levels_curves"):
        disp = G.apply_levels_curves(disp, adj["levels_curves"])
    if on("lch"):
        lch = adj["lch"]
        if G.lch_is_active(lch):
            disp = cp.asarray(ops.apply_lch(cp.asnumpy(disp), lch), dtype=cp.float32)

    # 7. Light & Color (reclaim headroom for Highlight Protection like CPU pipeline)
    lc_hl_recover = on("light_color") and float(adj["light_color"].get("highlight", 0.0)) > 1e-4
    pc_hl_recover = on("picture_control") and float(adj["picture_control"].get("highlight", 0.0)) < -1e-4
    if on("light_color"):
        if lc_hl_recover and not pc_hl_recover and headroom is not None and float(headroom.max()) > 1e-5:
            sat_gate = G._sm(0.85, 0.95, disp)
            disp = disp + headroom * sat_gate
        disp = G.apply_light_color(disp, adj["light_color"])

    # 8. Color Booster
    if on("color_booster"):
        cb = adj["color_booster"]
        if abs(float(cb.get("amount", 0.0))) > 1e-4:
            disp = G.apply_color_booster(disp, cb)

    # 9. Dust Off in sensor space BEFORE any geometric lens remap / geometry
    if on("retouch"):
        dn = adj["retouch"].get("dust_off") or {}
        if dn.get("ref") or dust_ref is not None:
            disp = cp.asarray(ops.apply_dust_off(cp.asnumpy(disp), dn, {**ctx, "dust_ref": dust_ref}), dtype=cp.float32)

    # 9b. Lens corrections (GPU; radial remap / lateral CA / vignette / PF / diffraction)
    if on("lens") and _lens_active(adj["lens"]):
        if is_torch:
            res = None  # remap RawKernels are CUDA-only; run lens stage on CPU
        else:
            res = G.apply_lens_corrections(disp, adj["lens"], ctx)
        if res is None:
            res = cp.asarray(ops.apply_lens_corrections(cp.asnumpy(disp), adj["lens"], ctx), dtype=cp.float32)
        disp = res

    # 10. Geometry
    if on("geometry") and _geometry_active(adj["geometry"]):
        geom = adj["geometry"]
        res = G.apply_geometry_basic(disp, geom)
        if res is None:
            res = cp.asarray(ops.apply_geometry(cp.asnumpy(disp), geom, ctx), dtype=cp.float32)
        disp = res
    if stage_cache is not None and s10_key is not None and stage_cache._can_store(disp):
        stage_cache.put_s10(s10_key, cp.asnumpy(disp))

    disp = _post_s10_stages(disp, adj, on, ctx, cp, G)
    out = np.ascontiguousarray(cp.asnumpy(cp.clip(disp, 0.0, 1.0)), dtype=np.float32)
    del disp, headroom
    return out
