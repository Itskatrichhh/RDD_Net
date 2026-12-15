"""
Unified Stage 1 & Stage 2 RDD-Net Trainer with:
- YAML configuration
- Live flushed progress output & live_progress.txt
- CSV + TensorBoard metric logging
- Gradient accumulation + AMP mixed precision
- Full checkpointing & resumption (model, optimizer, scaler, scheduler, epoch, best metrics, seed)
- Periodic validation PSNR, SSIM, MAE, MSE + visual comparison panels
"""
import os
import sys
import csv
import time
import math
import yaml
import random
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.rdd import Net as RDD_Net
from training.losses import RDDNetLoss
from evaluation.metrics import compute_psnr, compute_ssim, compute_mae, compute_mse, save_visual_comparison
from data_pipeline.datasets import (
    RainMotionDataset,
    RainSynDataset,
    NTURainDataset,
    IRDETemporalSynthDataset,
    CustomSimDataset,
    MultiSourceConcatDataset,
    DomainAwareMultiSourceSampler,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg, device):
    mc = cfg["model"]
    model = RDD_Net(
        num_channels=mc.get("num_channels", 3),
        base_filter=mc.get("base_filter", 256),
        feat=mc.get("feat", 64),
        num_stages=mc.get("num_stages", 3),
        n_resblock=mc.get("n_resblock", 2),
        nFrames=mc.get("nFrames", 7),
        scale_factor=mc.get("scale_factor", 4),
    ).to(device)
    return model


def load_weights_flexible(model, ckpt_path):
    obj = torch.load(ckpt_path, map_location="cpu")
    sd = obj["model_state"] if (isinstance(obj, dict) and "model_state" in obj) else obj
    cleaned = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(cleaned, strict=True)
    return obj


@torch.no_grad()
def evaluate_validation(model, val_loaders: dict, criterion, device, use_amp: bool, vis_dir: str = None, epoch: int = 0):
    model.eval()
    results = {}
    all_psnr, all_ssim = [], []

    for ds_name, loader in val_loaders.items():
        psnrs, ssims, maes, mses, losses = [], [], [], [], []
        saved_vis = 0
        for batch_idx, batch in enumerate(loader):
            x = batch["key_rain"].to(device, non_blocking=True)
            y_gt = batch["key_gt"].to(device, non_blocking=True)
            neis_t = batch["neighbors"].to(device, non_blocking=True)
            neis = [neis_t[:, i] for i in range(neis_t.size(1))]
            y_rs = batch["rain_map"].to(device, non_blocking=True)
            y_mot = batch["motion_map"].to(device, non_blocking=True)
            has_rain = batch["has_rain"].to(device)
            has_motion = batch["has_motion"].to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                pred_b, pred_s, pred_m = model(x, neis, None)
                loss, _ = criterion(pred_b, pred_s, pred_m, y_gt, y_rs, y_mot, has_rain, has_motion)
            losses.append(float(loss.item()))

            pb_np = np.clip(pred_b.float().cpu().numpy(), 0.0, 1.0)
            gt_np = np.clip(y_gt.float().cpu().numpy(), 0.0, 1.0)
            in_np = np.clip(x.float().cpu().numpy(), 0.0, 1.0)
            ps_np = np.clip(pred_s.float().cpu().numpy(), 0.0, 1.0)

            for b in range(pb_np.shape[0]):
                pb_img = pb_np[b].transpose(1, 2, 0)
                gt_img = gt_np[b].transpose(1, 2, 0)
                in_img = in_np[b].transpose(1, 2, 0)
                ps_img = ps_np[b].transpose(1, 2, 0)
                p = compute_psnr(pb_img, gt_img)
                s = compute_ssim(pb_img, gt_img)
                psnrs.append(p)
                ssims.append(s)
                maes.append(compute_mae(pb_img, gt_img))
                mses.append(compute_mse(pb_img, gt_img))

                if vis_dir and saved_vis < 4 and batch_idx % max(1, len(loader) // 4) == 0 and b == 0:
                    out_p = os.path.join(vis_dir, f"{ds_name}_ep{epoch:03d}_{saved_vis:02d}.png")
                    save_visual_comparison(
                        out_p, in_img, pb_img, gt_img, ps_img,
                        title_extra=f"ep{epoch} PSNR={p:.2f} SSIM={s:.3f}"
                    )
                    saved_vis += 1

        if psnrs:
            results[ds_name] = {
                "psnr": float(np.mean(psnrs)),
                "ssim": float(np.mean(ssims)),
                "mae": float(np.mean(maes)),
                "mse": float(np.mean(mses)),
                "loss": float(np.mean(losses)),
                "n": len(psnrs),
            }
            all_psnr.append(results[ds_name]["psnr"])
            all_ssim.append(results[ds_name]["ssim"])

    results["__mean__"] = {
        "psnr": float(np.mean(all_psnr)) if all_psnr else 0.0,
        "ssim": float(np.mean(all_ssim)) if all_ssim else 0.0,
    }
    return results


def build_datasets(cfg):
    exp = cfg["experiment_name"]
    dc = cfg["data"]
    nFrames = dc.get("nFrames", 7)
    ps = dc.get("patch_size", 128)
    aug = dc.get("data_augmentation", True)

    if "stage1" in exp:
        train_ds = RainMotionDataset(
            dc["rainmotion_root"], split="Train", nFrames=nFrames, patch_size=ps,
            data_augmentation=aug, max_windows=0,
        )
        max_w = dc.get("max_train_windows_per_epoch", 0)
        sampler = RandomSampler(train_ds, replacement=False, num_samples=min(max_w, len(train_ds))) if (max_w and max_w > 0) else None
        val_rm = RainMotionDataset(
            dc["rainmotion_root"], split="Test", nFrames=nFrames, patch_size=ps,
            data_augmentation=False, val_stride=dc.get("val_stride", 3),
        )
        return train_ds, sampler, {"RainMotion": val_rm}

    # Stage 2 Multi-Dataset
    paths = dc["paths"]
    ds_rm = RainMotionDataset(paths["rainmotion_root"], split="Train", nFrames=nFrames, patch_size=ps, data_augmentation=aug)
    ds_light = RainSynDataset(paths["rainsyn_light_root"], split="train", dataset_name="RainSynLight25", nFrames=nFrames, patch_size=ps, data_augmentation=aug)
    ds_heavy = RainSynDataset(paths["rainsyn_complex_root"], split="train", dataset_name="RainSynComplex25", nFrames=nFrames, patch_size=ps, data_augmentation=aug)
    ds_rainsyn = MultiSourceConcatDataset({"RainSynLight25": ds_light, "RainSynComplex25": ds_heavy})
    ds_irde = IRDETemporalSynthDataset(paths["irde_synth_root"], split="train", nFrames=nFrames, patch_size=ps, data_augmentation=aug)
    ds_custom = CustomSimDataset(paths["custom_sim_root"], split="train", nFrames=nFrames, patch_size=ps, data_augmentation=aug)
    ds_irde_and_sim = MultiSourceConcatDataset({"IRDE_Temporal_Synth": ds_irde, "Custom_Simulation": ds_custom})
    ds_ntu = NTURainDataset(paths["nturain_root"], split="train", nFrames=nFrames, patch_size=ps, data_augmentation=aug)

    named = {
        "rainmotion": ds_rm,
        "rainsyn": ds_rainsyn,
        "irde_synth": ds_irde_and_sim,
        "nturain": ds_ntu,
    }
    multi_train = MultiSourceConcatDataset(named)
    sampler = DomainAwareMultiSourceSampler(
        multi_train,
        dc["sampling_proportions"],
        samples_per_epoch=dc.get("samples_per_epoch", 800),
        seed=cfg.get("seed", 123),
    )

    val_loaders_ds = {
        "RainMotion": RainMotionDataset(paths["rainmotion_root"], split="Test", nFrames=nFrames, patch_size=ps, data_augmentation=False, val_stride=4),
        "RainSynLight25": RainSynDataset(paths["rainsyn_light_root"], split="test", dataset_name="RainSynLight25", nFrames=nFrames, patch_size=ps, data_augmentation=False),
        "RainSynComplex25": RainSynDataset(paths["rainsyn_complex_root"], split="test", dataset_name="RainSynComplex25", nFrames=nFrames, patch_size=ps, data_augmentation=False),
        "IRDE_Synth": IRDETemporalSynthDataset(paths["irde_synth_root"], split="val", nFrames=nFrames, patch_size=ps, data_augmentation=False),
        "Custom_Sim": CustomSimDataset(paths["custom_sim_root"], split="val", nFrames=nFrames, patch_size=ps, data_augmentation=False),
    }
    # Cap val sets to keep validation fast & informative
    for k, vds in val_loaders_ds.items():
        if len(vds) > 80:
            vds.samples = vds.samples[::max(1, len(vds) // 80)][:80]

    return multi_train, sampler, val_loaders_ds


def train_main(cfg_path: str, resume_path: str = None, override_epochs: int = None, override_max_windows: int = None):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    if override_epochs is not None:
        cfg["training"]["epochs"] = override_epochs
    if override_max_windows is not None and "max_train_windows_per_epoch" in cfg["data"]:
        cfg["data"]["max_train_windows_per_epoch"] = override_max_windows

    seed = cfg.get("seed", 123)
    set_seed(seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")

    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    log_dir = cfg["paths"]["log_dir"]
    res_dir = cfg["paths"]["results_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    class _Tee:
        def __init__(self, stream, file_path):
            self.stream = stream
            self.f = open(file_path, "a", encoding="utf-8", buffering=1)
        def write(self, msg):
            self.stream.write(msg)
            self.f.write(msg)
        def flush(self):
            self.stream.flush()
            self.f.flush()
    sys.stdout = _Tee(sys.stdout, os.path.join(log_dir, "console.log"))

    with open(os.path.join(log_dir, "used_config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    train_ds, sampler, val_ds_map = build_datasets(cfg)
    tc = cfg["training"]
    bs = tc["batch_size"]
    accum = tc.get("grad_accum_steps", 1)
    nw = cfg["data"].get("num_workers", 0)

    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=sampler, shuffle=(sampler is None),
        num_workers=nw, pin_memory=True, drop_last=False,
    )
    val_loaders = {
        name: DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
        for name, ds in val_ds_map.items() if len(ds) > 0
    }

    model = build_model(cfg, device)
    lc = cfg["losses"]
    criterion = RDDNetLoss(
        w_bg=lc.get("w_bg", 1.0),
        w_rain=lc.get("w_rain", 1.0),
        w_motion=lc.get("w_motion", 1.0),
        w_edge=lc.get("w_edge", 0.0),
        motion_scale=lc.get("motion_scale", 1.0),
    ).to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=tc["lr"],
        weight_decay=tc.get("weight_decay", 5e-5),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=tc.get("lr_decay_step", 60),
        gamma=tc.get("lr_decay_gamma", 0.1),
    )
    use_amp = tc.get("use_amp", True) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    best_psnr = -1.0
    best_ssim = -1.0
    no_improve = 0

    init_ckpt = cfg["model"].get("init_checkpoint")
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        for pg in optimizer.param_groups:
            pg["lr"] = tc["lr"]
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_psnr = ckpt.get("best_psnr", -1.0)
        best_ssim = ckpt.get("best_ssim", -1.0)
        print(f"[Resume] Loaded checkpoint epoch {ckpt['epoch']} (best PSNR={best_psnr:.2f}, SSIM={best_ssim:.4f}, lr={tc['lr']})", flush=True)
    elif init_ckpt and os.path.exists(init_ckpt):
        load_weights_flexible(model, init_ckpt)
        print(f"[Init] Initialized model weights from {init_ckpt}", flush=True)

    csv_path = os.path.join(log_dir, "metrics.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "lr", "train_loss", "train_bg", "train_rain", "train_motion", "train_psnr", "val_psnr", "val_ssim", "epoch_sec", "val_details"])

    tb = SummaryWriter(log_dir=os.path.join(log_dir, "tb"))
    total_epochs = tc["epochs"]
    print(f"=== Starting {cfg['experiment_name']} | device={device} | amp={use_amp} | bs={bs}x{accum} | train_len={len(train_ds)} | epochs={start_epoch}..{total_epochs} ===", flush=True)

    # Initial baseline validation before epoch 1
    init_val = evaluate_validation(model, val_loaders, criterion, device, use_amp, vis_dir=res_dir, epoch=0)
    print(f"[Epoch 000 Init Val] Mean PSNR={init_val['__mean__']['psnr']:.2f} dB | SSIM={init_val['__mean__']['ssim']:.4f} | details={ {k: (round(v['psnr'],2), round(v['ssim'],4)) for k,v in init_val.items() if k!='__mean__'} }", flush=True)

    for epoch in range(start_epoch, total_epochs + 1):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad()
        t_ep = time.time()
        stats = {"total": 0.0, "bg": 0.0, "rain": 0.0, "motion": 0.0, "psnr": 0.0, "n": 0}
        ds_counts = {}

        num_batches = len(train_loader)
        for step, batch in enumerate(train_loader, 1):
            t0 = time.time()
            x = batch["key_rain"].to(device, non_blocking=True)
            y_gt = batch["key_gt"].to(device, non_blocking=True)
            neis_t = batch["neighbors"].to(device, non_blocking=True)
            neis = [neis_t[:, i] for i in range(neis_t.size(1))]
            y_rs = batch["rain_map"].to(device, non_blocking=True)
            y_mot = batch["motion_map"].to(device, non_blocking=True)
            has_rain = batch["has_rain"].to(device)
            has_motion = batch["has_motion"].to(device)

            for dname in batch["dataset"]:
                ds_counts[dname] = ds_counts.get(dname, 0) + 1

            with torch.cuda.amp.autocast(enabled=use_amp):
                pred_b, pred_s, pred_m = model(x, neis, None)
                loss, ldict = criterion(pred_b, pred_s, pred_m, y_gt, y_rs, y_mot, has_rain, has_motion)
                loss_scaled = loss / accum

            scaler.scale(loss_scaled).backward()

            if step % accum == 0 or step == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tc.get("grad_clip_norm", 1.0))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            with torch.no_grad():
                pb_c = torch.clamp(pred_b.float(), 0.0, 1.0)
                mse = torch.mean((pb_c - y_gt.float()) ** 2)
                psnr_b = 10.0 * torch.log10(1.0 / (mse + 1e-8)).item()

            stats["total"] += ldict["loss_total"]
            stats["bg"] += ldict["loss_bg"]
            stats["rain"] += ldict["loss_rain"]
            stats["motion"] += ldict["loss_motion"]
            stats["psnr"] += psnr_b
            stats["n"] += 1

            if step % tc.get("log_interval_steps", 10) == 0 or step == num_batches:
                dt_b = time.time() - t0
                msg = (f"[Ep {epoch:03d}/{total_epochs:03d}] Step {step:03d}/{num_batches:03d} | "
                       f"Loss={ldict['loss_total']:.4f} (B={ldict['loss_bg']:.4f}, S={ldict['loss_rain']:.4f}, M={ldict['loss_motion']:.3f}) | "
                       f"TrainPSNR={psnr_b:.2f} dB | {dt_b:.2f}s/it")
                print(msg, flush=True)
                with open(os.path.join(log_dir, "live_progress.txt"), "w") as lf:
                    lf.write(msg + "\n")

        scheduler.step()
        ep_sec = time.time() - t_ep
        n = max(1, stats["n"])
        tr_tot = stats["total"] / n
        tr_bg = stats["bg"] / n
        tr_rn = stats["rain"] / n
        tr_mt = stats["motion"] / n
        tr_ps = stats["psnr"] / n
        cur_lr = optimizer.param_groups[0]["lr"]

        tb.add_scalar("train/loss_total", tr_tot, epoch)
        tb.add_scalar("train/loss_bg", tr_bg, epoch)
        tb.add_scalar("train/loss_rain", tr_rn, epoch)
        tb.add_scalar("train/loss_motion", tr_mt, epoch)
        tb.add_scalar("train/psnr", tr_ps, epoch)
        tb.add_scalar("train/lr", cur_lr, epoch)

        val_psnr_mean, val_ssim_mean = "", ""
        val_details_str = ""
        if epoch % tc.get("val_interval", 5) == 0 or epoch == total_epochs or epoch == 1:
            vres = evaluate_validation(model, val_loaders, criterion, device, use_amp, vis_dir=res_dir, epoch=epoch)
            vp = vres["__mean__"]["psnr"]
            vs = vres["__mean__"]["ssim"]
            val_psnr_mean = f"{vp:.4f}"
            val_ssim_mean = f"{vs:.6f}"
            val_details_str = str({k: {"psnr": round(v["psnr"], 3), "ssim": round(v["ssim"], 4)} for k, v in vres.items() if k != "__mean__"})
            tb.add_scalar("val/mean_psnr", vp, epoch)
            tb.add_scalar("val/mean_ssim", vs, epoch)
            for k, v in vres.items():
                if k != "__mean__":
                    tb.add_scalar(f"val/{k}_psnr", v["psnr"], epoch)
                    tb.add_scalar(f"val/{k}_ssim", v["ssim"], epoch)

            print(f"==> [Ep {epoch:03d} VAL] Mean PSNR={vp:.2f} dB | Mean SSIM={vs:.4f} | Time={ep_sec:.1f}s | {val_details_str}", flush=True)

            if vp > best_psnr:
                best_psnr = vp
                best_ssim = vs
                no_improve = 0
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "best_psnr": best_psnr,
                    "best_ssim": best_ssim,
                    "config": cfg,
                    "seed": seed,
                    "dataset_composition": ds_counts,
                }, os.path.join(ckpt_dir, "best_model.pth"))
                print(f"    [Best Saved] PSNR={best_psnr:.2f} dB, SSIM={best_ssim:.4f}", flush=True)
            else:
                no_improve += tc.get("val_interval", 5)

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, cur_lr, f"{tr_tot:.5f}", f"{tr_bg:.5f}", f"{tr_rn:.5f}", f"{tr_mt:.5f}", f"{tr_ps:.3f}", val_psnr_mean, val_ssim_mean, f"{ep_sec:.1f}", val_details_str])

        # Always save latest resumable checkpoint
        if epoch % tc.get("save_interval", 10) == 0 or epoch == total_epochs:
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "best_psnr": best_psnr,
                "best_ssim": best_ssim,
                "config": cfg,
                "seed": seed,
                "dataset_composition": ds_counts,
            }, os.path.join(ckpt_dir, f"checkpoint_ep{epoch:03d}.pth"))

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_psnr": best_psnr,
            "best_ssim": best_ssim,
            "config": cfg,
            "seed": seed,
        }, os.path.join(ckpt_dir, "latest.pth"))

        patience = tc.get("early_stopping_patience", 0)
        if patience > 0 and no_improve >= patience:
            print(f"[Early Stopping] No improvement for {no_improve} epochs. Stopping.", flush=True)
            break

    tb.close()
    print(f"=== Finished {cfg['experiment_name']} | Best PSNR={best_psnr:.2f} dB, Best SSIM={best_ssim:.4f} ===", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_windows", type=int, default=None)
    args = parser.parse_args()
    train_main(args.config, args.resume, args.epochs, args.max_windows)
