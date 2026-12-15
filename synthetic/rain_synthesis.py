"""
Temporally Consistent Synthetic Video Rain Generator based on RDD-Net Eq. (2):
    I_1 = B_1 + S_1
    I_t = B_t + (S_{t-1} shifted by M_{(t-1)->t}) + R_t,   t in [2, T]

Generates oversized physically parameterized rain streak canvases and crops moving
windows along the dominant rain velocity vector, while adding newly appearing streaks R_t
to simulate camera/scene dynamics. Saves aligned:
  - clean background B_t
  - rainy input I_t
  - rain streak map S_t
  - rain motion map M_t (dx, dy)
  - sequence metadata JSON
"""
import os
import json
import math
import random
import cv2
import numpy as np


INTENSITY_PRESETS = {
    "light":  {"density": (0.0008, 0.0018), "length": (14, 24), "thickness": (1, 1), "alpha": (0.28, 0.45), "new_ratio": 0.12},
    "medium": {"density": (0.0020, 0.0040), "length": (20, 34), "thickness": (1, 2), "alpha": (0.40, 0.62), "new_ratio": 0.18},
    "heavy":  {"density": (0.0045, 0.0080), "length": (26, 44), "thickness": (1, 2), "alpha": (0.55, 0.80), "new_ratio": 0.25},
    "dense":  {"density": (0.0085, 0.0140), "length": (32, 54), "thickness": (2, 3), "alpha": (0.68, 0.95), "new_ratio": 0.30},
}


def _render_rain_canvas(canvas_h: int, canvas_w: int, angle_deg: float, length: int, thickness: int, density: float, rng: np.random.Generator) -> np.ndarray:
    """Renders realistic motion-blurred anisotropic rain streaks onto a large canvas."""
    rad = math.radians(angle_deg)
    dx = math.cos(rad) * length
    dy = math.sin(rad) * length

    ksize = max(abs(int(dx)), abs(int(dy))) * 2 + 5
    if ksize % 2 == 0:
        ksize += 1
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    cx, cy = ksize // 2, ksize // 2
    p1 = (int(round(cx - dx / 2)), int(round(cy - dy / 2)))
    p2 = (int(round(cx + dx / 2)), int(round(cy + dy / 2)))
    cv2.line(kernel, p1, p2, 1.0, thickness=thickness, lineType=cv2.LINE_AA)
    kernel = cv2.GaussianBlur(kernel, (3, 3), 0.7)
    s = kernel.sum()
    if s > 1e-6:
        kernel /= s

    # Multi-scale rain particles with brightness variation
    noise = (rng.random((canvas_h, canvas_w), dtype=np.float32) < density).astype(np.float32)
    bright_mod = rng.uniform(0.5, 1.25, size=(canvas_h, canvas_w)).astype(np.float32)
    streaks = cv2.filter2D(noise * bright_mod, -1, kernel)
    # Normalize peak streak energy gently
    p99 = np.percentile(streaks, 99.8) if streaks.max() > 0 else 1.0
    streaks = np.clip(streaks / max(p99, 1e-5), 0.0, 1.0)
    return streaks


def synthesize_temporal_rain_sequence(
    clean_frames: list,
    intensity: str = "medium",
    angle_deg: float = None,
    speed_px: float = None,
    lighting: str = "preserve",
    camera_motion: str = "static",
    modality: str = "rgb",
    seed: int = 42,
):
    """
    Applies RDD-Net Eq. (2) temporal rain synthesis to a list of clean uint8 RGB frames.
    Returns dict with clean_seq, rain_seq, streak_seq, motion_seq, metadata.
    """
    rng = np.random.default_rng(seed)
    T = len(clean_frames)
    h, w, _ = clean_frames[0].shape
    preset = INTENSITY_PRESETS[intensity]

    if angle_deg is None:
        angle_deg = float(rng.uniform(70.0, 110.0))  # downward with wind tilt
    if speed_px is None:
        speed_px = float(rng.uniform(18.0, 42.0))

    length = int(rng.integers(preset["length"][0], preset["length"][1] + 1))
    thickness = int(rng.integers(preset["thickness"][0], preset["thickness"][1] + 1))
    density = float(rng.uniform(*preset["density"]))
    alpha = float(rng.uniform(*preset["alpha"]))

    rad = math.radians(angle_deg)
    vx = speed_px * math.cos(rad)
    vy = speed_px * math.sin(rad)

    # Oversized primary rain canvas (to allow continuous advection across T frames)
    pad_x = int(abs(vx) * T) + 128
    pad_y = int(abs(vy) * T) + 128
    canvas_h = h + 2 * pad_y
    canvas_w = w + 2 * pad_x

    primary_canvas = _render_rain_canvas(canvas_h, canvas_w, angle_deg, length, thickness, density, rng)
    # Secondary sparse layer for newly appearing streaks R_t (camera motion / turbulence)
    new_density = density * preset["new_ratio"]
    new_canvas = _render_rain_canvas(canvas_h, canvas_w, angle_deg + float(rng.uniform(-4, 4)), max(8, length // 2), 1, new_density, rng)

    # Optional lighting/camera-pan modulation on clean frames (applied consistently to clean & rain!)
    clean_out, rain_out, streak_out, motion_out = [], [], [], []
    cam_dx, cam_dy = (float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-0.8, 0.8))) if camera_motion == "pan" else (0.0, 0.0)
    illum_scale = {"preserve": 1.0, "daylight": 1.05, "low_light": 0.65, "night": 0.42}.get(lighting, 1.0)

    # Start origin inside oversized canvas
    ox0 = pad_x if vx >= 0 else canvas_w - w - pad_x
    oy0 = pad_y if vy >= 0 else canvas_h - h - pad_y

    for t in range(T):
        bt = clean_frames[t].astype(np.float32) / 255.0
        if camera_motion == "pan" and t > 0:
            M_cam = np.float32([[1, 0, cam_dx * t], [0, 1, cam_dy * t]])
            bt = cv2.warpAffine(bt, M_cam, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        if illum_scale != 1.0:
            bt = np.clip(bt * illum_scale, 0.0, 1.0)
        if modality in ("mwir", "swir", "snir"):
            # Preserve single-band IR luminance characteristics across 3 channels
            gray = cv2.cvtColor((bt * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            bt = np.stack([gray, gray, gray], axis=2)

        # Advect along (-vx, -vy) so streaks fall forward along (+vx, +vy)
        cx = int(round(ox0 - vx * t)) % max(1, canvas_w - w)
        cy = int(round(oy0 - vy * t)) % max(1, canvas_h - h)
        s_adv = primary_canvas[cy:cy + h, cx:cx + w]

        # Newly appearing streaks R_t for t >= 1
        if t == 0:
            s_t = s_adv
        else:
            rx = int(rng.integers(0, max(1, canvas_w - w)))
            ry = int(rng.integers(0, max(1, canvas_h - h)))
            r_t = new_canvas[ry:ry + h, rx:rx + w]
            s_t = np.clip(s_adv + 0.5 * r_t, 0.0, 1.0)

        # Physical screen-like additive blending weighted by alpha
        s_rgb = np.stack([s_t, s_t, s_t], axis=2) * alpha
        if modality in ("mwir", "swir", "snir"):
            # IR rain attenuation + scatter is milder/lower contrast
            s_rgb *= 0.75
        it = np.clip(bt + s_rgb * (1.0 - 0.25 * bt), 0.0, 1.0)

        clean_out.append((bt * 255.0).round().astype(np.uint8))
        rain_out.append((it * 255.0).round().astype(np.uint8))
        streak_out.append((np.clip(it - bt, 0.0, 1.0) * 255.0).round().astype(np.uint8))
        motion_out.append((float(round(vx, 2)), float(round(vy, 2))))

    metadata = {
        "intensity": intensity,
        "angle_deg": round(angle_deg, 2),
        "speed_px": round(speed_px, 2),
        "vx": round(vx, 3),
        "vy": round(vy, 3),
        "length": length,
        "thickness": thickness,
        "density": round(density, 6),
        "alpha": round(alpha, 3),
        "lighting": lighting,
        "camera_motion": camera_motion,
        "modality": modality,
        "num_frames": T,
        "resolution": [w, h],
    }
    return {
        "clean": clean_out,
        "rain": rain_out,
        "streak": streak_out,
        "motion": motion_out,
        "metadata": metadata,
    }


def save_synthetic_sequence(out_dir: str, seq_dict: dict):
    os.makedirs(out_dir, exist_ok=True)
    for sub in ["clean", "rain", "streak"]:
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for i, (bc, rc, sc) in enumerate(zip(seq_dict["clean"], seq_dict["rain"], seq_dict["streak"]), 1):
        fn = f"{i:05d}.png"
        cv2.imwrite(os.path.join(out_dir, "clean", fn), cv2.cvtColor(bc, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_dir, "rain", fn), cv2.cvtColor(rc, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_dir, "streak", fn), cv2.cvtColor(sc, cv2.COLOR_RGB2BGR))
    np.savetxt(os.path.join(out_dir, "motion.txt"), np.array(seq_dict["motion"], dtype=np.float32), delimiter=",", fmt="%.3f")
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(seq_dict["metadata"], f, indent=2)
