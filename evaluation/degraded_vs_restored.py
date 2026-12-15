"""
Generates a dedicated Degraded Input vs. Stage 2 Restored Video comparison:
1. Computes identical metrics (PSNR, SSIM, MAE, MSE, Edge Corr, Flicker MAE, Warping MSE)
   for BOTH the Degraded Rainy Input and the Stage 2 Restored Output.
2. Saves side-by-side MP4 comparison videos (Degraded Input | Stage 2 Restored [| Ground Truth])
   and consecutive-frame PNG strips.
3. Writes CSV and Markdown reports:
   - results/degraded_vs_restored/degraded_vs_restored.csv
   - reports/degraded_vs_restored_report.md
"""
import os
import sys
import csv
import json
import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation.evaluate_all import load_model, img_to_tensor
from evaluation.metrics import (
    compute_psnr,
    compute_ssim,
    compute_mae,
    compute_mse,
    compute_edge_preservation,
    compute_temporal_metrics,
)


def to_u8_bgr(arr):
    return cv2.cvtColor((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def make_labeled_panel(arr_rgb, label):
    bgr = to_u8_bgr(arr_rgb)
    h, w = bgr.shape[:2]
    bar = np.zeros((28, w, 3), dtype=np.uint8)
    cv2.putText(bar, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, bgr])


@torch.no_grad()
def evaluate_pair_compare(model, rain_paths, gt_paths=None, nFrames=7, device=torch.device("cuda:0"),
                          crop_888=False, max_frames=14, save_mp4_path=None, save_strip_path=None, fps=6.0):
    tt = nFrames // 2
    end_idx = min(len(rain_paths) - tt, tt + max_frames)
    inputs, preds, gts = [], [], []

    in_m = {"psnr": [], "ssim": [], "mae": [], "mse": [], "edge": []}
    pr_m = {"psnr": [], "ssim": [], "mae": [], "mse": [], "edge": []}

    video_frames = []
    for k_idx in range(tt, end_idx):
        in_arr, x = img_to_tensor(rain_paths[k_idx], crop_888=crop_888)
        neis = []
        for off in range(-tt, tt + 1):
            if off != 0:
                _, nt = img_to_tensor(rain_paths[k_idx + off], crop_888=crop_888)
                neis.append(nt.to(device))
        x = x.to(device)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            pred_b, _, _ = model(x, neis, None)
        pb_arr = np.clip(pred_b.squeeze(0).float().cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)

        inputs.append(in_arr)
        preds.append(pb_arr)

        if gt_paths is not None:
            gt_arr, _ = img_to_tensor(gt_paths[k_idx], crop_888=crop_888)
            gts.append(gt_arr)

            p_in, s_in = compute_psnr(in_arr, gt_arr), compute_ssim(in_arr, gt_arr)
            p_pr, s_pr = compute_psnr(pb_arr, gt_arr), compute_ssim(pb_arr, gt_arr)

            in_m["psnr"].append(p_in); in_m["ssim"].append(s_in)
            in_m["mae"].append(compute_mae(in_arr, gt_arr)); in_m["mse"].append(compute_mse(in_arr, gt_arr))
            in_m["edge"].append(compute_edge_preservation(in_arr, gt_arr))

            pr_m["psnr"].append(p_pr); pr_m["ssim"].append(s_pr)
            pr_m["mae"].append(compute_mae(pb_arr, gt_arr)); pr_m["mse"].append(compute_mse(pb_arr, gt_arr))
            pr_m["edge"].append(compute_edge_preservation(pb_arr, gt_arr))

            if save_mp4_path or save_strip_path:
                panels = [
                    make_labeled_panel(in_arr, f"Degraded Input ({p_in:.2f}dB / {s_in:.3f})"),
                    make_labeled_panel(pb_arr, f"Stage2 Restored ({p_pr:.2f}dB / {s_pr:.3f})"),
                    make_labeled_panel(gt_arr, "Ground Truth"),
                ]
                video_frames.append(np.hstack(panels))
        else:
            if save_mp4_path or save_strip_path:
                panels = [
                    make_labeled_panel(in_arr, "Degraded Input (Real)"),
                    make_labeled_panel(pb_arr, "Stage2 Restored"),
                ]
                video_frames.append(np.hstack(panels))

    t_in = compute_temporal_metrics(inputs, gts if gts else None)
    t_pr = compute_temporal_metrics(preds, gts if gts else None)

    if save_mp4_path and video_frames:
        os.makedirs(os.path.dirname(save_mp4_path), exist_ok=True)
        vh, vw = video_frames[0].shape[:2]
        vw_out = cv2.VideoWriter(save_mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
        for vf in video_frames:
            vw_out.write(vf)
        vw_out.release()

    if save_strip_path and len(video_frames) >= 3:
        os.makedirs(os.path.dirname(save_strip_path), exist_ok=True)
        idxs = [0, len(video_frames) // 2, len(video_frames) - 1]
        strip = np.vstack([video_frames[i] for i in idxs])
        cv2.imwrite(save_strip_path, strip)

    res = {
        "n_frames": len(preds),
        "in_flicker": t_in["flicker_mae"],
        "pr_flicker": t_pr["flicker_mae"],
        "in_warp_mse": t_in["warping_mse"],
        "pr_warp_mse": t_pr["warping_mse"],
    }
    if gts:
        res.update({
            "in_psnr": float(np.mean(in_m["psnr"])),
            "pr_psnr": float(np.mean(pr_m["psnr"])),
            "in_ssim": float(np.mean(in_m["ssim"])),
            "pr_ssim": float(np.mean(pr_m["ssim"])),
            "in_mae": float(np.mean(in_m["mae"])),
            "pr_mae": float(np.mean(pr_m["mae"])),
            "in_mse": float(np.mean(in_m["mse"])),
            "pr_mse": float(np.mean(pr_m["mse"])),
            "in_edge": float(np.mean(in_m["edge"])),
            "pr_edge": float(np.mean(pr_m["edge"])),
        })
    return res


def main():
    ckpt = os.path.join(ROOT, "checkpoints", "stage2_multidataset", "best_model.pth")
    out_dir = os.path.join(ROOT, "results", "degraded_vs_restored")
    vid_dir = os.path.join(out_dir, "videos")
    strip_dir = os.path.join(out_dir, "strips")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(ckpt, n_resblock=2, device=device)

    paired_groups = []

    # 1. RainMotion Test (same 4 seqs as evaluate_all)
    rm_test = os.path.join(ROOT, "RainMotion", "Test")
    rm_gt = os.path.join(ROOT, "RainMotion", "Test_GT")
    rm_seqs = sorted(os.listdir(rm_test))
    rm_seqs = rm_seqs[::max(1, len(rm_seqs) // 4)][:4]
    rm_res = []
    for i, sq in enumerate(rm_seqs):
        sp = os.path.join(rm_test, sq)
        gp = os.path.join(rm_gt, sq.split("_")[0] + "_GT")
        fs = sorted([f for f in os.listdir(sp) if f.endswith(".jpg") and not f.startswith("rs-")])
        r = evaluate_pair_compare(
            model, [os.path.join(sp, f) for f in fs], [os.path.join(gp, f) for f in fs],
            device=device, max_frames=14,
            save_mp4_path=os.path.join(vid_dir, f"RainMotion_{sq}.mp4") if i < 2 else None,
            save_strip_path=os.path.join(strip_dir, f"RainMotion_{sq}_strip.png") if i == 0 else None,
        )
        rm_res.append(r)
    paired_groups.append(("RainMotion_Test", "RGB", "Mixed motion", rm_res))

    # 2 & 3. RainSynLight25 & RainSynComplex25
    for name, inten in [("RainSynLight25", "Light"), ("RainSynComplex25", "Heavy + haze")]:
        sp_root = os.path.join(ROOT, "processed_data", name, "test")
        vids = sorted(os.listdir(sp_root), key=lambda x: int(x) if x.isdigit() else 999)[:4]
        rs = []
        for i, v in enumerate(vids):
            vp = os.path.join(sp_root, v)
            ids = sorted(
                set(int(f[4:-4]) for f in os.listdir(vp) if f.startswith("gtc-") and f.endswith(".jpg") and f[4:-4].isdigit())
                & set(int(f[4:-4]) for f in os.listdir(vp) if f.startswith("rfc-") and f.endswith(".jpg") and f[4:-4].isdigit())
            )
            r = evaluate_pair_compare(
                model,
                [os.path.join(vp, f"rfc-{k}.jpg") for k in ids],
                [os.path.join(vp, f"gtc-{k}.jpg") for k in ids],
                device=device, crop_888=True, max_frames=15,
                save_mp4_path=os.path.join(vid_dir, f"{name}_vid{v}.mp4") if i == 0 else None,
                save_strip_path=os.path.join(strip_dir, f"{name}_vid{v}_strip.png") if i == 0 else None,
            )
            rs.append(r)
        paired_groups.append((f"{name}_Test", "RGB", inten, rs))

    # 4. NTURain Test
    ntu_test = os.path.join(ROOT, "processed_data", "NTURain", "Dataset_Testing_Synthetic")
    ntu_dirs = sorted([d for d in os.listdir(ntu_test) if os.path.isdir(os.path.join(ntu_test, d)) and "_Rain" in d])[:4]
    ntu_rs = []
    for i, d in enumerate(ntu_dirs):
        dp = os.path.join(ntu_test, d)
        gp = os.path.join(ntu_test, d.split("_")[0] + "_GT")
        fs = sorted([f for f in os.listdir(dp) if f.endswith(".jpg") and os.path.exists(os.path.join(gp, f))])
        r = evaluate_pair_compare(
            model, [os.path.join(dp, f) for f in fs], [os.path.join(gp, f) for f in fs],
            device=device, max_frames=15,
            save_mp4_path=os.path.join(vid_dir, f"NTURain_{d}.mp4") if i == 0 else None,
            save_strip_path=os.path.join(strip_dir, f"NTURain_{d}_strip.png") if i == 0 else None,
        )
        ntu_rs.append(r)
    paired_groups.append(("NTURain_Test", "RGB", "Synthetic", ntu_rs))

    # 5. Custom Simulation (held-out)
    val_conds = [
        ("02_weather_severity", "heavy_severe"),
        ("03_spatial_perspectives", "centered_crop_1.25x"),
        ("03_spatial_perspectives", "mirrored_perspective"),
        ("03_spatial_perspectives", "wide_view"),
    ]
    cs_rs = []
    for i, (grp, cond) in enumerate(val_conds):
        r_dir = os.path.join(ROOT, grp, cond, "rain")
        g_dir = os.path.join(ROOT, grp, cond, "ground_truth")
        fs = [f"{k:06d}.png" for k in range(97, 115)]
        r = evaluate_pair_compare(
            model, [os.path.join(r_dir, f) for f in fs], [os.path.join(g_dir, f) for f in fs],
            device=device, max_frames=8,
            save_mp4_path=os.path.join(vid_dir, f"CustomSim_{cond}.mp4") if i in (0, 3) else None,
            save_strip_path=os.path.join(strip_dir, f"CustomSim_{cond}_strip.png") if i == 3 else None,
        )
        cs_rs.append(r)
    paired_groups.append(("Custom_Simulation_Val", "RGB", "Heavy + perspectives", cs_rs))

    # 6. IRDE Temporal Synth (Val C0042)
    irde_val = os.path.join(ROOT, "processed_data", "IRDE_Temporal_Synth", "val")
    for seq in sorted(os.listdir(irde_val)):
        sp = os.path.join(irde_val, seq)
        meta = json.load(open(os.path.join(sp, "metadata.json")))
        fs = sorted(os.listdir(os.path.join(sp, "rain")))
        save_vis = meta["modality"] in ("mwir", "swir") or seq.endswith("heavy_preserve_pan_rgb")
        r = evaluate_pair_compare(
            model,
            [os.path.join(sp, "rain", f) for f in fs],
            [os.path.join(sp, "clean", f) for f in fs],
            device=device, max_frames=20,
            save_mp4_path=os.path.join(vid_dir, f"IRDE_{seq}.mp4") if save_vis else None,
            save_strip_path=os.path.join(strip_dir, f"IRDE_{seq}_strip.png") if save_vis else None,
        )
        paired_groups.append((f"IRDE_Synth_{seq}", meta["modality"].upper(), meta["intensity"], [r]))

    # 7. Unpaired DRDO_real videos (save side-by-side MP4 & strip for each modality)
    drdo_real = os.path.join(ROOT, "DRDO_real")
    unpaired_rows = []
    for mod in sorted(os.listdir(drdo_real)):
        mp = os.path.join(drdo_real, mod)
        if not os.path.isdir(mp):
            continue
        ms = []
        for i, seq in enumerate(sorted(os.listdir(mp))[:4]):
            sp = os.path.join(mp, seq)
            fs = sorted([f for f in os.listdir(sp) if f.lower().endswith(".jpg")])
            if len(fs) < 10:
                continue
            r = evaluate_pair_compare(
                model, [os.path.join(sp, f) for f in fs], None,
                device=device, max_frames=24 if i == 0 else 16,
                save_mp4_path=os.path.join(vid_dir, f"DRDO_real_{seq}.mp4") if i == 0 else None,
                save_strip_path=os.path.join(strip_dir, f"DRDO_real_{seq}_strip.png") if i == 0 else None,
                fps=8.0,
            )
            ms.append(r)
        if ms:
            unpaired_rows.append({
                "dataset": f"DRDO_real_{mod}",
                "modality": mod,
                "n_seqs": len(ms),
                "in_flicker": round(float(np.mean([x["in_flicker"] for x in ms])), 5),
                "pr_flicker": round(float(np.mean([x["pr_flicker"] for x in ms])), 5),
                "in_warp_mse": round(float(np.mean([x["in_warp_mse"] for x in ms])), 6),
                "pr_warp_mse": round(float(np.mean([x["pr_warp_mse"] for x in ms])), 6),
            })

    # Aggregate paired rows
    paired_rows = []
    for ds_name, mod, inten, rlist in paired_groups:
        in_p = float(np.mean([x["in_psnr"] for x in rlist]))
        pr_p = float(np.mean([x["pr_psnr"] for x in rlist]))
        in_s = float(np.mean([x["in_ssim"] for x in rlist]))
        pr_s = float(np.mean([x["pr_ssim"] for x in rlist]))
        in_mae = float(np.mean([x["in_mae"] for x in rlist]))
        pr_mae = float(np.mean([x["pr_mae"] for x in rlist]))
        in_mse = float(np.mean([x["in_mse"] for x in rlist]))
        pr_mse = float(np.mean([x["pr_mse"] for x in rlist]))
        in_ed = float(np.mean([x["in_edge"] for x in rlist]))
        pr_ed = float(np.mean([x["pr_edge"] for x in rlist]))
        in_fl = float(np.mean([x["in_flicker"] for x in rlist]))
        pr_fl = float(np.mean([x["pr_flicker"] for x in rlist]))

        row = {
            "dataset": ds_name,
            "modality": mod,
            "intensity": inten,
            "n_seqs": len(rlist),
            "degraded_psnr": round(in_p, 3),
            "restored_psnr": round(pr_p, 3),
            "delta_psnr": round(pr_p - in_p, 3),
            "degraded_ssim": round(in_s, 4),
            "restored_ssim": round(pr_s, 4),
            "delta_ssim": round(pr_s - in_s, 4),
            "degraded_mae": round(in_mae, 5),
            "restored_mae": round(pr_mae, 5),
            "mae_reduction_pct": round(100.0 * (in_mae - pr_mae) / max(in_mae, 1e-8), 2),
            "degraded_mse": round(in_mse, 6),
            "restored_mse": round(pr_mse, 6),
            "degraded_edge": round(in_ed, 4),
            "restored_edge": round(pr_ed, 4),
            "degraded_flicker": round(in_fl, 5),
            "restored_flicker": round(pr_fl, 5),
        }
        paired_rows.append(row)
        print(f"[Degraded vs Restored] {ds_name:44s} | PSNR {row['degraded_psnr']:.2f}->{row['restored_psnr']:.2f} ({row['delta_psnr']:+.2f}) | SSIM {row['degraded_ssim']:.4f}->{row['restored_ssim']:.4f} ({row['delta_ssim']:+.4f}) | MAE -{row['mae_reduction_pct']:.1f}%", flush=True)

    csv_path = os.path.join(out_dir, "degraded_vs_restored.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    # Write Markdown Report
    md_path = os.path.join(ROOT, "reports", "degraded_vs_restored_report.md")
    lines = [
        "# Degraded Input vs. Stage 2 Restored Video Comparison Report",
        "",
        f"**Model Checkpoint:** `{ckpt}`  ",
        "**Comparison Scope:** Identical test/validation video frames evaluated on **Degraded Input (Rainy)** vs. **Stage 2 Restored Output**, measured against Ground Truth where available and temporal consistency everywhere.",
        "",
        "---",
        "",
        "## 1. Paired Datasets & Simulated Multispectral Bands (Degraded vs. Restored)",
        "",
        "| Dataset | Modality | Rain / Condition | Degraded PSNR → Restored PSNR (Δ) | Degraded SSIM → Restored SSIM (Δ) | MAE Reduction | Edge Corr (In → Restored) | Flicker (In → Restored) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in paired_rows:
        lines.append(
            f"| `{r['dataset']}` | {r['modality']} | {r['intensity']} | "
            f"`{r['degraded_psnr']:.2f} → {r['restored_psnr']:.2f} dB` (**`{r['delta_psnr']:+.2f}`**) | "
            f"`{r['degraded_ssim']:.4f} → {r['restored_ssim']:.4f}` (**`{r['delta_ssim']:+.4f}`**) | "
            f"**`-{r['mae_reduction_pct']:.1f}%`** (`{r['degraded_mae']:.4f} → {r['restored_mae']:.4f}`) | "
            f"`{r['degraded_edge']:.3f} → {r['restored_edge']:.3f}` | "
            f"`{r['degraded_flicker']:.4f} → {r['restored_flicker']:.4f}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Unpaired Real-World Multispectral Cameras (`DRDO_real` — No Ground Truth)",
        "",
        "| Camera Modality | Sequences | Input Flicker → Restored Flicker | Input Warp MSE → Restored Warp MSE |",
        "|---|---:|---:|---:|",
    ]
    for u in unpaired_rows:
        fl_pct = 100.0 * (u["in_flicker"] - u["pr_flicker"]) / max(u["in_flicker"], 1e-8)
        wp_pct = 100.0 * (u["in_warp_mse"] - u["pr_warp_mse"]) / max(u["in_warp_mse"], 1e-8)
        lines.append(
            f"| `{u['dataset']}` | {u['n_seqs']} | "
            f"`{u['in_flicker']:.5f} → {u['pr_flicker']:.5f}` (`-{fl_pct:.1f}%`) | "
            f"`{u['in_warp_mse']:.6f} → {u['pr_warp_mse']:.6f}` (`-{wp_pct:.1f}%`) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Generated Side-by-Side Comparison Videos & Frame Strips",
        "",
        f"- **Side-by-side MP4 videos (`Degraded Input | Stage 2 Restored [| Ground Truth]`):** `{vid_dir}`",
    ]
    for fn in sorted(os.listdir(vid_dir)):
        lines.append(f"  - `{fn}`")
    lines += [
        f"- **Multi-frame temporal strips (`PNG`):** `{strip_dir}`",
    ]
    for fn in sorted(os.listdir(strip_dir)):
        lines.append(f"  - `{fn}`")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved report to {md_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
