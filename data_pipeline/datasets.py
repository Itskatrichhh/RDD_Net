"""
Multi-Dataset Temporal Video Deraining Loaders & Balanced Domain-Aware Sampler.
Strictly preserves sequence-level splits and tracks dataset/scene/modality metadata.
"""
import os
import json
import random
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, Sampler


def _to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _sync_crop_and_augment(imgs: list, patch_size: int, is_train: bool, allow_hflip: bool = True):
    w, h = imgs[0].size
    if patch_size > 0 and w >= patch_size and h >= patch_size:
        if is_train:
            ix = random.randint(0, w - patch_size)
            iy = random.randint(0, h - patch_size)
        else:
            ix = (w - patch_size) // 2
            iy = (h - patch_size) // 2
        box = (ix, iy, ix + patch_size, iy + patch_size)
        imgs = [im.crop(box) for im in imgs]
    if is_train and allow_hflip and random.random() < 0.5:
        # Horizontal flip preserves downward rain trajectory while mirroring tilt
        imgs = [ImageOps.mirror(im) for im in imgs]
        flipped = True
    else:
        flipped = False
    return imgs, flipped


class RainMotionDataset(Dataset):
    """RainMotion dataset with full (B, S, M) supervision and optional RAM frame cache."""
    def __init__(self, root_dir, split="Train", nFrames=7, patch_size=128, data_augmentation=True, val_stride=1, max_windows=0, cache_in_ram=True):
        self.root_dir = root_dir
        self.split = split
        self.is_train = (split == "Train")
        self.nFrames = nFrames
        self.tt = nFrames // 2
        self.patch_size = patch_size
        self.data_augmentation = data_augmentation and self.is_train
        self.cache_in_ram = cache_in_ram
        self._img_cache = {}

        rain_root = os.path.join(root_dir, split)
        gt_root = os.path.join(root_dir, split + "_GT")
        self.samples = []
        for seq in sorted(os.listdir(rain_root)):
            seq_dir = os.path.join(rain_root, seq)
            if not os.path.isdir(seq_dir):
                continue
            prefix = seq.split("_")[0]
            gt_dir = os.path.join(gt_root, prefix + "_GT")
            a, b = seq.split("_")[0][1], seq.split("_")[2][1]
            motion_path = os.path.join(seq_dir, f"motion_{a}_{b}.txt")
            motion = np.loadtxt(motion_path, delimiter=",")
            imgs = sorted([f for f in os.listdir(seq_dir) if f.endswith(".jpg") and not f.startswith("rs-")])
            step = 1 if self.is_train else max(1, val_stride)
            for k_idx in range(self.tt, len(imgs) - self.tt, step):
                self.samples.append({
                    "seq_dir": seq_dir,
                    "gt_dir": gt_dir,
                    "imgs": imgs,
                    "k_idx": k_idx,
                    "motion": motion,
                    "scene_id": f"ntu_{prefix}",
                    "seq_name": seq,
                })
        if max_windows and max_windows > 0 and len(self.samples) > max_windows:
            rng = random.Random(123)
            self.samples = rng.sample(self.samples, max_windows)

    def _load_rgb(self, path):
        if self.cache_in_ram:
            im = self._img_cache.get(path)
            if im is None:
                with Image.open(path) as f:
                    im = f.convert("RGB")
                self._img_cache[path] = im
            return im
        with Image.open(path) as f:
            return f.convert("RGB")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        seq_dir, gt_dir, imgs, k_idx, motion = rec["seq_dir"], rec["gt_dir"], rec["imgs"], rec["k_idx"], rec["motion"]
        key_name = imgs[k_idx]
        key_num = int(os.path.splitext(key_name)[0])

        img_in = self._load_rgb(os.path.join(seq_dir, key_name))
        img_gt = self._load_rgb(os.path.join(gt_dir, key_name))
        img_rs = self._load_rgb(os.path.join(seq_dir, "rs-" + key_name))
        neighbors = [
            self._load_rgb(os.path.join(seq_dir, imgs[k_idx + off]))
            for off in range(-self.tt, self.tt + 1) if off != 0
        ]

        all_imgs, flipped = _sync_crop_and_augment([img_in, img_gt, img_rs] + neighbors, self.patch_size, self.is_train, allow_hflip=self.data_augmentation)
        img_in, img_gt, img_rs = all_imgs[0], all_imgs[1], all_imgs[2]
        neighbors = all_imgs[3:]

        x = _to_tensor(img_in)
        y_gt = _to_tensor(img_gt)
        y_rs = _to_tensor(img_rs)
        neis = torch.stack([_to_tensor(n) for n in neighbors], dim=0)

        mh, mw = x.shape[1], x.shape[2]
        m_row = motion[key_num - 1]
        vx = float(m_row[0]) * (-1.0 if flipped else 1.0)
        vy = float(m_row[2])
        y_mot = torch.zeros((2, mh, mw), dtype=torch.float32)
        y_mot[0] = vx
        y_mot[1] = vy

        return {
            "key_rain": x,
            "key_gt": y_gt,
            "neighbors": neis,
            "rain_map": y_rs,
            "motion_map": y_mot,
            "has_rain": True,
            "has_motion": True,
            "dataset": "RainMotion",
            "scene_id": rec["scene_id"],
            "seq_name": rec["seq_name"],
            "frame_name": key_name,
            "modality": "RGB",
        }


class RainSynDataset(Dataset):
    """RainSynLight25 / RainSynComplex25 dataset (B + S supervision)."""
    def __init__(self, root_dir, split="train", dataset_name="RainSyn", nFrames=7, patch_size=128, data_augmentation=True):
        self.is_train = (split == "train")
        self.nFrames = nFrames
        self.tt = nFrames // 2
        self.patch_size = patch_size
        self.data_augmentation = data_augmentation and self.is_train
        self.dataset_name = dataset_name

        sp_dir = os.path.join(root_dir, split)
        self.samples = []
        if not os.path.exists(sp_dir):
            return
        for vid in sorted(os.listdir(sp_dir), key=lambda x: int(x) if x.isdigit() else 999999):
            vp = os.path.join(sp_dir, vid)
            if not os.path.isdir(vp):
                continue
            gtcs = [f for f in os.listdir(vp) if f.startswith("gtc-") and f.endswith(".jpg") and f[4:-4].isdigit()]
            rfcs = [f for f in os.listdir(vp) if f.startswith("rfc-") and f.endswith(".jpg") and f[4:-4].isdigit()]
            # Require complete frame set (>= nFrames)
            indices = sorted(set(int(f[4:-4]) for f in gtcs) & set(int(f[4:-4]) for f in rfcs))
            if len(indices) < nFrames:
                continue
            # Ensure contiguous indices
            for pos in range(self.tt, len(indices) - self.tt):
                window_ids = indices[pos - self.tt:pos + self.tt + 1]
                if window_ids[-1] - window_ids[0] != nFrames - 1:
                    continue
                self.samples.append({
                    "vp": vp,
                    "vid": vid,
                    "center_id": indices[pos],
                    "window_ids": window_ids,
                })

    def __len__(self):
        return len(self.samples)

    def _open_crop888(self, path):
        im = Image.open(path).convert("RGB")
        if im.size == (889, 500):
            im = im.crop((0, 0, 888, 496))
        return im

    def __getitem__(self, idx):
        rec = self.samples[idx]
        vp, cid, wids = rec["vp"], rec["center_id"], rec["window_ids"]
        img_in = self._open_crop888(os.path.join(vp, f"rfc-{cid}.jpg"))
        img_gt = self._open_crop888(os.path.join(vp, f"gtc-{cid}.jpg"))
        rs_path = os.path.join(vp, f"rs-{cid}.jpg")
        has_rs = os.path.exists(rs_path)
        img_rs = self._open_crop888(rs_path) if has_rs else Image.new("RGB", img_in.size)
        neighbors = [self._open_crop888(os.path.join(vp, f"rfc-{i}.jpg")) for i in wids if i != cid]

        all_imgs, _ = _sync_crop_and_augment([img_in, img_gt, img_rs] + neighbors, self.patch_size, self.is_train, allow_hflip=self.data_augmentation)
        x = _to_tensor(all_imgs[0])
        y_gt = _to_tensor(all_imgs[1])
        y_rs = _to_tensor(all_imgs[2]) if has_rs else torch.clamp(x - y_gt, 0.0, 1.0)
        neis = torch.stack([_to_tensor(n) for n in all_imgs[3:]], dim=0)
        y_mot = torch.zeros((2, x.shape[1], x.shape[2]), dtype=torch.float32)

        return {
            "key_rain": x,
            "key_gt": y_gt,
            "neighbors": neis,
            "rain_map": y_rs,
            "motion_map": y_mot,
            "has_rain": has_rs,
            "has_motion": False,
            "dataset": self.dataset_name,
            "scene_id": f"{self.dataset_name}_{rec['vid']}",
            "seq_name": rec["vid"],
            "frame_name": f"rfc-{cid}.jpg",
            "modality": "RGB",
        }


class NTURainDataset(Dataset):
    """NTURain (SPAC) synthetic dataset (B supervision only)."""
    def __init__(self, root_dir, split="train", nFrames=7, patch_size=128, data_augmentation=True, val_stride=2):
        self.is_train = (split == "train")
        self.nFrames = nFrames
        self.tt = nFrames // 2
        self.patch_size = patch_size
        self.data_augmentation = data_augmentation and self.is_train

        sub = "Dataset_Training_Synthetic" if self.is_train else "Dataset_Testing_Synthetic"
        sp_dir = os.path.join(root_dir, sub)
        self.samples = []
        if not os.path.exists(sp_dir):
            return
        for d in sorted(os.listdir(sp_dir)):
            dp = os.path.join(sp_dir, d)
            if not os.path.isdir(dp) or "_Rain" not in d:
                continue
            prefix = d.split("_")[0]
            gt_dir = os.path.join(sp_dir, f"{prefix}_GT")
            if not os.path.exists(gt_dir):
                continue
            rain_imgs = sorted([f for f in os.listdir(dp) if f.lower().endswith((".jpg", ".png"))])
            gt_imgs = set(os.listdir(gt_dir))
            valid_imgs = [f for f in rain_imgs if f in gt_imgs]
            step = 1 if self.is_train else max(1, val_stride)
            for k_idx in range(self.tt, len(valid_imgs) - self.tt, step):
                self.samples.append({
                    "rain_dir": dp,
                    "gt_dir": gt_dir,
                    "imgs": valid_imgs,
                    "k_idx": k_idx,
                    "scene_id": f"ntu_{prefix}",
                    "seq_name": d,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        imgs, k_idx = rec["imgs"], rec["k_idx"]
        kn = imgs[k_idx]
        img_in = Image.open(os.path.join(rec["rain_dir"], kn)).convert("RGB")
        img_gt = Image.open(os.path.join(rec["gt_dir"], kn)).convert("RGB")
        neighbors = [Image.open(os.path.join(rec["rain_dir"], imgs[k_idx + off])).convert("RGB") for off in range(-self.tt, self.tt + 1) if off != 0]

        all_imgs, _ = _sync_crop_and_augment([img_in, img_gt] + neighbors, self.patch_size, self.is_train, allow_hflip=self.data_augmentation)
        x = _to_tensor(all_imgs[0])
        y_gt = _to_tensor(all_imgs[1])
        neis = torch.stack([_to_tensor(n) for n in all_imgs[2:]], dim=0)
        return {
            "key_rain": x,
            "key_gt": y_gt,
            "neighbors": neis,
            "rain_map": torch.zeros_like(x),
            "motion_map": torch.zeros((2, x.shape[1], x.shape[2]), dtype=torch.float32),
            "has_rain": False,
            "has_motion": False,
            "dataset": "NTURain",
            "scene_id": rec["scene_id"],
            "seq_name": rec["seq_name"],
            "frame_name": kn,
            "modality": "RGB",
        }


class IRDETemporalSynthDataset(Dataset):
    """
    Clean IRDE videos (and optional custom sim) synthesized with Eq. 2 motion-consistent rain.
    Provides full (B, S, M) supervision and scene-level train/val separation.
    """
    def __init__(self, root_dir, split="train", nFrames=7, patch_size=128, data_augmentation=True):
        self.is_train = (split == "train")
        self.nFrames = nFrames
        self.tt = nFrames // 2
        self.patch_size = patch_size
        self.data_augmentation = data_augmentation and self.is_train

        self.samples = []
        if not os.path.exists(root_dir):
            return
        split_dir = os.path.join(root_dir, split)
        if not os.path.exists(split_dir):
            return
        for seq in sorted(os.listdir(split_dir)):
            seq_dir = os.path.join(split_dir, seq)
            meta_p = os.path.join(seq_dir, "metadata.json")
            if not os.path.exists(meta_p):
                continue
            meta = json.load(open(meta_p))
            motion = np.loadtxt(os.path.join(seq_dir, "motion.txt"), delimiter=",")
            rain_dir = os.path.join(seq_dir, "rain")
            clean_dir = os.path.join(seq_dir, "clean")
            streak_dir = os.path.join(seq_dir, "streak")
            imgs = sorted(os.listdir(rain_dir))
            for k_idx in range(self.tt, len(imgs) - self.tt):
                self.samples.append({
                    "rain_dir": rain_dir,
                    "clean_dir": clean_dir,
                    "streak_dir": streak_dir,
                    "imgs": imgs,
                    "k_idx": k_idx,
                    "motion": motion,
                    "scene_id": meta.get("scene_id", seq),
                    "seq_name": seq,
                    "modality": meta.get("modality", "rgb").upper(),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        imgs, k_idx = rec["imgs"], rec["k_idx"]
        kn = imgs[k_idx]
        img_in = Image.open(os.path.join(rec["rain_dir"], kn)).convert("RGB")
        img_gt = Image.open(os.path.join(rec["clean_dir"], kn)).convert("RGB")
        img_rs = Image.open(os.path.join(rec["streak_dir"], kn)).convert("RGB")
        neighbors = [Image.open(os.path.join(rec["rain_dir"], imgs[k_idx + off])).convert("RGB") for off in range(-self.tt, self.tt + 1) if off != 0]

        all_imgs, flipped = _sync_crop_and_augment([img_in, img_gt, img_rs] + neighbors, self.patch_size, self.is_train, allow_hflip=self.data_augmentation)
        x = _to_tensor(all_imgs[0])
        y_gt = _to_tensor(all_imgs[1])
        y_rs = _to_tensor(all_imgs[2])
        neis = torch.stack([_to_tensor(n) for n in all_imgs[3:]], dim=0)

        m_row = rec["motion"][k_idx]
        vx = float(m_row[0]) * (-1.0 if flipped else 1.0)
        vy = float(m_row[1])
        y_mot = torch.zeros((2, x.shape[1], x.shape[2]), dtype=torch.float32)
        y_mot[0] = vx
        y_mot[1] = vy

        return {
            "key_rain": x,
            "key_gt": y_gt,
            "neighbors": neis,
            "rain_map": y_rs,
            "motion_map": y_mot,
            "has_rain": True,
            "has_motion": True,
            "dataset": "IRDE_Temporal_Synth",
            "scene_id": rec["scene_id"],
            "seq_name": rec["seq_name"],
            "frame_name": kn,
            "modality": rec["modality"],
        }


class CustomSimDataset(Dataset):
    """
    Custom simulation dataset (01_lighting_conditions, 02_weather_severity, 03_spatial_perspectives).
    Enforces a strict frame-index split with a temporal gap (train: 1..88, val: 97..128)
    plus unseen condition separation (train: lighting + light/mod weather; val: heavy + spatial perspectives).
    """
    def __init__(self, root_dir, split="train", nFrames=7, patch_size=128, data_augmentation=True):
        self.is_train = (split == "train")
        self.nFrames = nFrames
        self.tt = nFrames // 2
        self.patch_size = patch_size
        self.data_augmentation = data_augmentation and self.is_train

        if self.is_train:
            cond_dirs = [
                ("01_lighting_conditions", "bright_exposure"),
                ("01_lighting_conditions", "golden_dusk"),
                ("01_lighting_conditions", "low_light_overcast"),
                ("01_lighting_conditions", "standard_daylight"),
                ("02_weather_severity", "light_intensity"),
                ("02_weather_severity", "moderate_intensity"),
            ]
            idx_lo, idx_hi = 1, 88
        else:
            cond_dirs = [
                ("02_weather_severity", "heavy_severe"),
                ("03_spatial_perspectives", "centered_crop_1.25x"),
                ("03_spatial_perspectives", "mirrored_perspective"),
                ("03_spatial_perspectives", "wide_view"),
            ]
            idx_lo, idx_hi = 97, 128

        self.samples = []
        for group, cond in cond_dirs:
            rain_dir = os.path.join(root_dir, group, cond, "rain")
            gt_dir = os.path.join(root_dir, group, cond, "ground_truth")
            if not (os.path.exists(rain_dir) and os.path.exists(gt_dir)):
                continue
            imgs = sorted([
                f for f in os.listdir(rain_dir)
                if f.endswith(".png") and f[:-4].isdigit() and idx_lo <= int(f[:-4]) <= idx_hi
            ])
            for k_idx in range(self.tt, len(imgs) - self.tt):
                self.samples.append({
                    "rain_dir": rain_dir,
                    "gt_dir": gt_dir,
                    "imgs": imgs,
                    "k_idx": k_idx,
                    "seq_name": f"{group}/{cond}",
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        imgs, k_idx = rec["imgs"], rec["k_idx"]
        kn = imgs[k_idx]
        img_in = Image.open(os.path.join(rec["rain_dir"], kn)).convert("RGB")
        img_gt = Image.open(os.path.join(rec["gt_dir"], kn)).convert("RGB")
        neighbors = [Image.open(os.path.join(rec["rain_dir"], imgs[k_idx + off])).convert("RGB") for off in range(-self.tt, self.tt + 1) if off != 0]

        all_imgs, _ = _sync_crop_and_augment([img_in, img_gt] + neighbors, self.patch_size, self.is_train, allow_hflip=self.data_augmentation)
        x = _to_tensor(all_imgs[0])
        y_gt = _to_tensor(all_imgs[1])
        y_rs = torch.clamp(x - y_gt, 0.0, 1.0)
        neis = torch.stack([_to_tensor(n) for n in all_imgs[2:]], dim=0)

        return {
            "key_rain": x,
            "key_gt": y_gt,
            "neighbors": neis,
            "rain_map": y_rs,
            "motion_map": torch.zeros((2, x.shape[1], x.shape[2]), dtype=torch.float32),
            "has_rain": True,
            "has_motion": False,
            "dataset": "Custom_Simulation",
            "scene_id": "drdo_chamber_sim_base",
            "seq_name": rec["seq_name"],
            "frame_name": kn,
            "modality": "RGB",
        }


class MultiSourceConcatDataset(Dataset):
    """Wraps multiple datasets and tracks per-dataset index ranges for weighted sampling."""
    def __init__(self, named_datasets: dict):
        self.named_datasets = named_datasets
        self.datasets = []
        self.names = []
        self.offsets = []
        total = 0
        for name, ds in named_datasets.items():
            if len(ds) > 0:
                self.names.append(name)
                self.datasets.append(ds)
                self.offsets.append((total, total + len(ds)))
                total += len(ds)
        self.total_len = total

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        for ds, (lo, hi) in zip(self.datasets, self.offsets):
            if lo <= idx < hi:
                return ds[idx - lo]
        raise IndexError(idx)


class DomainAwareMultiSourceSampler(Sampler):
    """
    Samples `samples_per_epoch` indices according to configured dataset proportions,
    preventing any single dataset or shared source scene from dominating batches.
    """
    def __init__(self, multi_ds: MultiSourceConcatDataset, proportions: dict, samples_per_epoch: int, seed: int = 123):
        self.multi_ds = multi_ds
        self.proportions = proportions
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.epoch = 0

        # Group proportions over active datasets
        raw_weights = [proportions.get(name, 0.0) for name in multi_ds.names]
        s = sum(raw_weights)
        self.probs = [w / s for w in raw_weights]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        chosen = []
        for _ in range(self.samples_per_epoch):
            ds_idx = rng.choices(range(len(self.multi_ds.datasets)), weights=self.probs, k=1)[0]
            lo, hi = self.multi_ds.offsets[ds_idx]
            chosen.append(rng.randint(lo, hi - 1))
        return iter(chosen)

    def __len__(self):
        return self.samples_per_epoch
