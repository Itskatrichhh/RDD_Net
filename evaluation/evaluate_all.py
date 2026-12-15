"""
Comprehensive Full-Resolution Evaluation & Visual Inspection Pipeline.
Evaluates trained checkpoints across:
1. Paired Benchmarks (PSNR, SSIM, MAE, MSE, Edge Preservation, Temporal Flicker & Warping MSE):
   - RainMotion (Test)
   - RainSynLight25 (test)
   - RainSynComplex25 (test)
   - NTURain (Dataset_Testing_Synthetic)
   - IRDE_Temporal_Synth (val, split by intensity & simulated modality)
2. Unpaired Real-World & Multispectral Cameras (NO ground truth -> NO PSNR/SSIM):
   - DRDO_real (CCD, MWIR, SNIR, SWIR)
   - NTURain RealRain (ra1..rb3)
   Reports temporal stability, edge preservation vs input, and saves visual comparisons.
"""
import os
import sys
import csv
import json
import argparse
import numpy as np
from PIL import Image
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.rdd import Net as RDD_Net
from evaluation.metrics import (
    compute_psnr,
    compute_ssim,
    compute_mae,
    compute_mse,
    compute_edge_preservation,
    compute_temporal_metrics,
    save_visual_comparison,
)


def load_model(ckpt_path, n_resblock=2, device="cuda:0"):
    model = RDD_Net(num_channels=3, base_filter=256, feat=64, num_stages=3, n_resblock=n_resblock, nFrames=7, scale_factor=4)
    obj = torch.load(ckpt_path, map_location="cpu")
    sd = obj["model_state"] if (isinstance(obj, dict) and "model_state" in obj) else obj
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def img_to_tensor(path, crop_888=False, resize_hw=None):
    im = Image.open(path).convert("RGB")
    if crop_888 and im.size == (889, 500):
        im = im.crop((0, 0, 888, 496))
    if resize_hw is not None:
        im = im.resize((resize_hw[1], resize_hw[0]), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
    return arr, t


@torch.no_grad()
def infer_sequence(model, rain_paths, gt_paths=None, nFrames=7, device="cuda:0", crop_888=False, max_frames=20, vis_dir=None, tag="seq"):
    tt = nFrames // 2
    preds, gts, inputs = [], [], []
    psnrs, ssims, maes, mses, edges = [], [], [], [], []

    end_idx = min(len(rain_paths) - tt, tt + max_frames)
    for k_idx in range(tt, end_idx):
        in_arr, x = img_to_tensor(rain_paths[k_idx], crop_888=crop_888)
        neis = []
        for off in range(-tt, tt + 1):
            if off != 0:
                _, nt = img_to_tensor(rain_paths[k_idx + off], crop_888=crop_888)
                neis.append(nt.to(device))
        x = x.to(device)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            pred_b, pred_s, _ = model(x, neis, None)
        pb_arr = np.clip(pred_b.squeeze(0).float().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
        ps_arr = np.clip(pred_s.squeeze(0).float().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)

        preds.append(pb_arr)
        inputs.append(in_arr)

        if gt_paths is not None:
            gt_arr, _ = img_to_tensor(gt_paths[k_idx], crop_888=crop_888)
            gts.append(gt_arr)
            p = compute_psnr(pb_arr, gt_arr)
            s = compute_ssim(pb_arr, gt_arr)
            psnrs.append(p)
            ssims.append(s)
            maes.append(compute_mae(pb_arr, gt_arr))
            mses.append(compute_mse(pb_arr, gt_arr))
            edges.append(compute_edge_preservation(pb_arr, gt_arr))
            if vis_dir and k_idx == tt:
                save_visual_comparison(
                    os.path.join(vis_dir, f"{tag}_f{k_idx:03d}.png"),
                    in_arr, pb_arr, gt_arr, ps_arr,
                    title_extra=f"PSNR={p:.2f} SSIM={s:.3f}"
                )
        else:
            if vis_dir and k_idx == tt:
                save_visual_comparison(
                    os.path.join(vis_dir, f"{tag}_f{k_idx:03d}.png"),
                    in_arr, pb_arr, None, ps_arr,
                    title_extra=tag
                )

    t_pred = compute_temporal_metrics(preds, gts if gts else None)
    t_in = compute_temporal_metrics(inputs, gts if gts else None)
    out = {
        "n_frames": len(preds),
        "flicker_pred": t_pred["flicker_mae"],
        "flicker_input": t_in["flicker_mae"],
        "warp_mse_pred": t_pred["warping_mse"],
        "warp_mse_input": t_in["warping_mse"],
    }
    if gt_paths is not None and psnrs:
        out.update({
            "psnr": float(np.mean(psnrs)),
            "ssim": float(np.mean(ssims)),
            "mae": float(np.mean(maes)),
            "mse": float(np.mean(mses)),
            "edge_corr": float(np.mean(edges)),
        })
    return out


def eval_paired_benchmarks(model, device, out_dir, max_seqs=8):
    vis_dir = os.path.join(out_dir, "visuals_paired")
    rows = []

    # 1. RainMotion Test (sample 1 per scene a1..b4, or all 40 if max_seqs>=40)
    rm_test = os.path.join(ROOT, "RainMotion", "Test")
    rm_gt = os.path.join(ROOT, "RainMotion", "Test_GT")
    seqs = sorted(os.listdir(rm_test))
    if max_seqs < len(seqs):
        seqs = seqs[::max(1, len(seqs) // max_seqs)][:max_seqs]
    rm_metrics = []
    for sq in seqs:
        sp = os.path.join(rm_test, sq)
        gp = os.path.join(rm_gt, sq.split("_")[0] + "_GT")
        fs = sorted([f for f in os.listdir(sp) if f.endswith(".jpg") and not f.startswith("rs-")])
        r_paths = [os.path.join(sp, f) for f in fs]
        g_paths = [os.path.join(gp, f) for f in fs]
        m = infer_sequence(model, r_paths, g_paths, device=device, max_frames=14, vis_dir=vis_dir, tag=f"RainMotion_{sq}")
        rm_metrics.append(m)
    rows.append(("RainMotion_Test", "RGB", "mixed_motion", rm_metrics))

    # 2 & 3. RainSynLight25 & RainSynComplex25 Test
    for name in ["RainSynLight25", "RainSynComplex25"]:
        sp_root = os.path.join(ROOT, "processed_data", name, "test")
        vids = sorted(os.listdir(sp_root), key=lambda x: int(x) if x.isdigit() else 999)[:max_seqs]
        ms = []
        for v in vids:
            vp = os.path.join(sp_root, v)
            ids = sorted(
                set(int(f[4:-4]) for f in os.listdir(vp) if f.startswith("gtc-") and f.endswith(".jpg") and f[4:-4].isdigit())
                & set(int(f[4:-4]) for f in os.listdir(vp) if f.startswith("rfc-") and f.endswith(".jpg") and f[4:-4].isdigit())
            )
            r_paths = [os.path.join(vp, f"rfc-{i}.jpg") for i in ids]
            g_paths = [os.path.join(vp, f"gtc-{i}.jpg") for i in ids]
            m = infer_sequence(model, r_paths, g_paths, device=device, crop_888=True, max_frames=15, vis_dir=vis_dir, tag=f"{name}_{v}")
            ms.append(m)
        rows.append((name + "_Test", "RGB", "light" if "Light" in name else "heavy", ms))

    # 4. NTURain Test
    ntu_test = os.path.join(ROOT, "processed_data", "NTURain", "Dataset_Testing_Synthetic")
    ntu_dirs = sorted([d for d in os.listdir(ntu_test) if os.path.isdir(os.path.join(ntu_test, d)) and "_Rain" in d])[:max_seqs]
    ntu_ms = []
    for d in ntu_dirs:
        dp = os.path.join(ntu_test, d)
        gp = os.path.join(ntu_test, d.split("_")[0] + "_GT")
        fs = sorted([f for f in os.listdir(dp) if f.endswith(".jpg") and os.path.exists(os.path.join(gp, f))])
        m = infer_sequence(model, [os.path.join(dp, f) for f in fs], [os.path.join(gp, f) for f in fs], device=device, max_frames=15, vis_dir=vis_dir, tag=f"NTURain_{d}")
        ntu_ms.append(m)
    rows.append(("NTURain_Test", "RGB", "synthetic", ntu_ms))

    # 5. IRDE Temporal Synth Val
    irde_val = os.path.join(ROOT, "processed_data", "IRDE_Temporal_Synth", "val")
    if os.path.exists(irde_val):
        for seq in sorted(os.listdir(irde_val)):
            sp = os.path.join(irde_val, seq)
            meta = json.load(open(os.path.join(sp, "metadata.json")))
            fs = sorted(os.listdir(os.path.join(sp, "rain")))
            m = infer_sequence(
                model,
                [os.path.join(sp, "rain", f) for f in fs],
                [os.path.join(sp, "clean", f) for f in fs],
                device=device, max_frames=20, vis_dir=vis_dir, tag=f"IRDE_{seq}",
            )
            rows.append((f"IRDE_Synth_{seq}", meta["modality"].upper(), meta["intensity"], [m]))

    summary = []
    for ds_name, mod, intensity, mlist in rows:
        if not mlist:
            continue
        agg = {
            "dataset": ds_name,
            "modality": mod,
            "intensity": intensity,
            "n_seqs": len(mlist),
            "psnr": round(float(np.mean([x["psnr"] for x in mlist])), 3),
            "ssim": round(float(np.mean([x["ssim"] for x in mlist])), 4),
            "mae": round(float(np.mean([x["mae"] for x in mlist])), 5),
            "mse": round(float(np.mean([x["mse"] for x in mlist])), 6),
            "edge_corr": round(float(np.mean([x["edge_corr"] for x in mlist])), 4),
            "flicker_pred": round(float(np.mean([x["flicker_pred"] for x in mlist])), 5),
            "flicker_input": round(float(np.mean([x["flicker_input"] for x in mlist])), 5),
            "warp_mse_pred": round(float(np.mean([x["warp_mse_pred"] for x in mlist])), 6),
        }
        summary.append(agg)
        print(f"[Paired Eval] {ds_name:35s} ({mod:4s}/{intensity:12s}): PSNR={agg['psnr']:.2f} dB | SSIM={agg['ssim']:.4f} | Edge={agg['edge_corr']:.4f} | Flicker {agg['flicker_input']:.4f}->{agg['flicker_pred']:.4f}", flush=True)
    return summary


def eval_unpaired_multispectral(model, device, out_dir):
    vis_dir = os.path.join(out_dir, "visuals_unpaired")
    summary = []
    drdo_real = os.path.join(ROOT, "DRDO_real")
    for mod in sorted(os.listdir(drdo_real)):
        mp = os.path.join(drdo_real, mod)
        if not os.path.isdir(mp):
            continue
        ms = []
        for seq in sorted(os.listdir(mp))[:4]:
            sp = os.path.join(mp, seq)
            fs = sorted([f for f in os.listdir(sp) if f.lower().endswith(".jpg")])
            if len(fs) < 10:
                continue
            m = infer_sequence(model, [os.path.join(sp, f) for f in fs], None, device=device, max_frames=16, vis_dir=vis_dir, tag=f"{mod}_{seq}")
            ms.append(m)
        if ms:
            agg = {
                "dataset": f"DRDO_real_{mod}",
                "modality": mod,
                "n_seqs": len(ms),
                "flicker_input": round(float(np.mean([x["flicker_input"] for x in ms])), 5),
                "flicker_pred": round(float(np.mean([x["flicker_pred"] for x in ms])), 5),
                "warp_mse_input": round(float(np.mean([x["warp_mse_input"] for x in ms])), 6),
                "warp_mse_pred": round(float(np.mean([x["warp_mse_pred"] for x in ms])), 6),
            }
            summary.append(agg)
            print(f"[Unpaired Multispectral] {agg['dataset']:18s}: Flicker {agg['flicker_input']:.4f}->{agg['flicker_pred']:.4f} | WarpMSE {agg['warp_mse_input']:.5f}->{agg['warp_mse_pred']:.5f}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--n_resblock", type=int, default=2)
    parser.add_argument("--max_seqs", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, n_resblock=args.n_resblock, device=device)

    paired = eval_paired_benchmarks(model, device, args.out_dir, max_seqs=args.max_seqs)
    unpaired = eval_unpaired_multispectral(model, device, args.out_dir)

    with open(os.path.join(args.out_dir, "paired_metrics.csv"), "w", newline="") as f:
        if paired:
            w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
            w.writeheader()
            w.writerows(paired)
    with open(os.path.join(args.out_dir, "unpaired_metrics.csv"), "w", newline="") as f:
        if unpaired:
            w = csv.DictWriter(f, fieldnames=list(unpaired[0].keys()))
            w.writeheader()
            w.writerows(unpaired)
    print(f"Saved evaluation results to {args.out_dir}", flush=True)
