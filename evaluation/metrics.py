"""
Image, Temporal, and Visual Quality Evaluation Metrics for Video Deraining.
"""
import os
import math
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn


def compute_psnr(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    mse = np.mean((pred - gt) ** 2)
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((data_range ** 2) / mse)


def compute_ssim(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.ndim == 3 and pred.shape[2] == 3:
        return float(ssim_fn(gt, pred, channel_axis=2, data_range=data_range))
    return float(ssim_fn(gt.squeeze(), pred.squeeze(), data_range=data_range))


def compute_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(gt, dtype=np.float64))))


def compute_mse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean((np.asarray(pred, dtype=np.float64) - np.asarray(gt, dtype=np.float64)) ** 2))


def compute_edge_preservation(pred: np.ndarray, gt: np.ndarray) -> float:
    """Sobel gradient magnitude correlation (edge preservation index)."""
    p_gray = cv2.cvtColor((np.clip(pred, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_gray = cv2.cvtColor((np.clip(gt, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gp = np.hypot(cv2.Sobel(p_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(p_gray, cv2.CV_32F, 0, 1, ksize=3))
    gg = np.hypot(cv2.Sobel(g_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_gray, cv2.CV_32F, 0, 1, ksize=3))
    gp_flat = gp.ravel() - gp.mean()
    gg_flat = gg.ravel() - gg.mean()
    denom = np.linalg.norm(gp_flat) * np.linalg.norm(gg_flat)
    if denom < 1e-8:
        return 1.0
    return float(np.dot(gp_flat, gg_flat) / denom)


def compute_temporal_metrics(pred_seq: list, ref_seq: list = None):
    """
    Computes temporal stability metrics on an ordered sequence of RGB frames in [0, 1].
    - flicker_mae: mean |frame[t] - frame[t-1]| (lower = smoother, compare vs GT/input)
    - warping_error: optical-flow (Farneback on ref_seq or pred_seq) warped frame difference MSE
    """
    if len(pred_seq) < 2:
        return {"flicker_mae": 0.0, "warping_mse": 0.0}

    flickers = []
    warp_errs = []
    for t in range(1, len(pred_seq)):
        f0 = np.asarray(pred_seq[t - 1], dtype=np.float32)
        f1 = np.asarray(pred_seq[t], dtype=np.float32)
        flickers.append(float(np.mean(np.abs(f1 - f0))))

        # Estimate motion from clean GT if available, otherwise from predicted sequence itself
        src0 = np.asarray(ref_seq[t - 1], dtype=np.float32) if ref_seq is not None else f0
        src1 = np.asarray(ref_seq[t], dtype=np.float32) if ref_seq is not None else f1
        g0 = cv2.cvtColor((np.clip(src0, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor((np.clip(src1, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        h, w = g0.shape
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]
        warped_f0 = cv2.remap(f0, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Valid mask away from border
        valid = (map_x >= 1) & (map_x <= w - 2) & (map_y >= 1) & (map_y <= h - 2)
        if valid.any():
            diff = (f1 - warped_f0)[valid]
            warp_errs.append(float(np.mean(diff ** 2)))

    return {
        "flicker_mae": float(np.mean(flickers)),
        "warping_mse": float(np.mean(warp_errs)) if warp_errs else 0.0,
    }


def save_visual_comparison(
    out_path: str,
    rain_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray = None,
    pred_rain: np.ndarray = None,
    title_extra: str = "",
):
    """
    Saves a labeled comparison panel (Input | RDD-Net Derained | Ground Truth | |Pred-GT| x5 | Pred Rain).
    All inputs expected in RGB float [0, 1].
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def to_u8_bgr(arr):
        return cv2.cvtColor((np.clip(arr, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def label(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (min(img.shape[1], 360), 26), (0, 0, 0), -1)
        cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    panels = [label(to_u8_bgr(rain_rgb), "Input Rainy"), label(to_u8_bgr(pred_rgb), f"RDD-Net {title_extra}".strip())]
    if gt_rgb is not None:
        panels.append(label(to_u8_bgr(gt_rgb), "Ground Truth"))
        err = np.clip(np.abs(pred_rgb - gt_rgb) * 5.0, 0, 1)
        panels.append(label(to_u8_bgr(err), "|Pred - GT| x5"))
    if pred_rain is not None:
        pr_vis = np.clip(pred_rain * 2.0, 0, 1)
        panels.append(label(to_u8_bgr(pr_vis), "Pred Rain x2"))

    grid = np.hstack(panels)
    cv2.imwrite(out_path, grid)
