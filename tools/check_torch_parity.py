import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from darkframe.engine import gpu, pipeline, rawio
from darkframe.model import adjustments as A

# rich synthetic frame > min_pixels
h, w = 400, 640
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
base = np.stack([
    0.15 + 0.55 * xx / w + 0.12 * np.sin(yy / 17.0),
    0.20 + 0.45 * yy / h + 0.10 * np.cos(xx / 23.0),
    0.35 + 0.25 * (xx + yy) / (w + h),
], axis=-1)
base[60:180, 80:300] = [0.85, 0.25, 0.15]
base[220:330, 360:580] = [0.12, 0.65, 0.30]
rng = np.random.default_rng(3)
img = np.clip(base + rng.normal(0, 0.015, base.shape).astype(np.float32), 0, 1.25).astype(np.float32)
im = rawio.ImageData(rgb=img, is_raw=False, source_size=(w, h), full_size=(w, h), scaled=False,
                     meta={"lens": "test", "focal_mm": 50, "iso": 800})

adj = A.default_adjustments()
adj["exposure"]["ev"] = 0.35
adj["white_balance"]["mode"] = "custom"
adj["white_balance"]["temp"] = 6200.0
adj["white_balance"]["tint"] = 8.0
adj["white_balance"]["fine_temp"] = 6.0
adj["white_balance"]["fine_tint"] = -4.0
adj["active_dlighting"] = "normal"
pc = adj["picture_control"]
pc["name"] = "vivid"
pc["clarity"] = 22.0
pc["sharpening"] = 3.0
pc["mid_sharp"] = 1.5
pc["contrast"] = 8.0
pc["saturation"] = 6.0
pc["brightness"] = 3.0
adj["levels_curves"]["in_black"] = 6.0
adj["levels_curves"]["in_white"] = 248.0
adj["levels_curves"]["gamma"] = 1.08
adj["light_color"]["shadow"] = 12.0
adj["light_color"]["highlight"] = 10.0
adj["color_booster"]["amount"] = 12.0
adj["noise_reduction"]["luminance"] = 18.0
adj["noise_reduction"]["color"] = 22.0
adj["noise_reduction"]["method"] = "camera_compatible"
adj["sharpness"]["mode"] = "unsharp"
adj["sharpness"]["amount"] = 25.0
adj["sharpness"]["radius"] = 1.0
adj["sharpness"]["threshold"] = 3.0
adj["geometry"]["rotation"] = 90
adj["geometry"]["flip_h"] = True
adj["geometry"]["crop"] = [0.05, 0.05, 0.8, 0.8]

print("backend", gpu.backend_name(), gpu.backend_label())
# torch GPU first
gpu.set_enabled(True)
info = {}
t = time.perf_counter(); og = pipeline.develop(im, adj, info=info); tg = time.perf_counter() - t
print("GPU/Torch", info, "wall", round(tg * 1000))
# CPU
gpu.set_enabled(False)
info2 = {}
t = time.perf_counter(); oc = pipeline.develop(im, adj, info=info2); tc = time.perf_counter() - t
print("CPU", info2, "wall", round(tc * 1000))
gpu.set_enabled(True)
d = np.abs(og - oc)
print("shape", og.shape, oc.shape, "max", float(d.max()), "mean", float(d.mean()), "p99", float(np.percentile(d, 99)))
assert og.shape == oc.shape
assert info.get("backend") == "GPU" and info.get("gpu_backend"), info
assert float(d.max()) < 0.02, f"torch parity max diff too high: {float(d.max())}"
assert float(d.mean()) < 0.002, f"torch parity mean diff too high: {float(d.mean())}"
print("TORCH PARITY OK")
