# RDD-Net Multi-Dataset Audit Report

**Audit Date:** 2026-12-07  
**Workspace:** `d:\mindurownbusiness\RDD-Net-main`  
**Policy:** Read-only audit; zero original dataset files modified, moved, renamed, or deleted.

---

## 1. Hardware & Software Environment Summary

| Component | Observed Specification | Notes / Constraints |
|---|---|---|
| **GPU** | NVIDIA RTX 2000 Ada Generation (16,380 MiB VRAM) | **WARNING:** `Kryptex.exe` (PID 20336) was observed saturating GPU at **100% util / 80–84°C / 69W of 70W**, causing WDDM TDR `CUDA error: unspecified launch failure` on `B=8` fp32 forward pass. Must pause/stop background GPU load before training. |
| **VRAM Budget** | 16 GB | Measured `B=1` (`128×128`, 7 frames, `n_resblock=2`) = **2,751.9 MB** (~2.75 GB). `B=8` fp32 exceeds 16 GB; use `batch_size=2` or `4` with gradient accumulation (`effective batch=8`), or verified AMP. |
| **CPU** | Intel Core Ultra 7 265 (20 cores / 20 logical processors) | Single-process or low-worker DataLoader recommended on Windows (`num_workers=0` or `2` with `spawn` guard). |
| **RAM** | 31.46 GB | Sufficient for caching frames/patches. |
| **Disk (`D:\`)** | 446.0 GB free (~415 GiB) | Plenty of space for `processed_data/` extraction and checkpoints. |
| **Python / PyTorch** | `py -3.10` -> PyTorch `2.1.2+cu118` (`cuda: True`) | Default `python` (3.11.9) does NOT have `torch` installed; always use `py -3.10`. |

---

## 2. Dataset Inventory & Archive Verification

### Summary Table

| Dataset | Location | Archive Status | Splits / Sequences | Frames / Files | Resolution / Format / Bit Depth | Paired GT | Rain Map ($S$) | Motion Map ($M$) | Supervised Compatible? |
|---|---|---|---|---|---|---|---|---|---|
| **RainMotion** | `RainMotion/` | Extracted & verified (0 bad seqs) | Train: 40 (8×5)<br>Test: 40 (8×5) | Train: 2,000 (50/seq) + 995 GT<br>Test: 800 (20/seq) + 1,682 GT | `640×480` RGB `.jpg` (8-bit `uint8`) | Yes (`Train_GT`, `Test_GT`) | Yes (`rs-*.jpg`) | Yes (`motion_*.txt`, `50×4`) | **Yes (Full $B+S+M$)** |
| **RainSynComplex25** | `video_rain_data_cvpr2018.zip` | **Not extracted** (100% intact inside zip) | Train: 190/190<br>Test: 25/25 | Train: 1,710 (9/seq)<br>Test: 775 (31/seq) | `889×500` RGB `.jpg` (`888×496` crop) | Yes (`gtc-*`, `gt-*`) | Yes (`rs-*`) | No (`fm-*`, `fmws-*` masks) | **Yes ($B+S$, after extraction to `processed_data/`)** |
| **RainSynLight25** | `video_rain_data_cvpr2018.zip` | **Partial zip** (truncated at 6.40/6.78 GB) | Train: **159/190** complete + 1 partial (`159`), **30 missing (`129..158`)**<br>Test: 25/25 intact | Train: 1,434 frames<br>Test: 775 (31/seq) | `889×500` RGB `.jpg` (`888×496` crop) | Yes (`gtc-*`, `gt-*`) | Yes (`rs-*`) | No | **Yes (159 train + 25 test, after recovery to `processed_data/`)** |
| **NTURain (SPAC)** | `SPAC-SupplementaryMaterials-master/` | **Unextracted `.rar`** (71/71 valid via `tar -tf`) | Train Syn: 24 (8×3)<br>Test Syn: 8 (8×1)<br>Test Real: 7 (+15 `.mp4`) | Train Syn: 4,160 archived files<br>Test Syn: 5,053 files<br>Test Real: 1,290 files | `640×480` RGB `.jpg` (8-bit `uint8`) | Yes (Syn only) | No | No | **Syn: $B$-only (100% BG overlap with RainMotion)**<br>Real: Eval only |
| **MS-CSC (.mat)** | `video_rain_data_cvpr2018/*.mat` & `MS-CSC/.../input/*.mat` | Extracted (MD5-identical duplicates) | 4 videos (`highway`, `park`, `wall`, `compfinal_small`) | 6 `.mat` files (×2 copies) | Varies | `highwayGT`, `parkGT` only | No | No | Legacy benchmark eval only |
| **IRDE Raw** | `DRDO_DATA_08-10/` | Extracted | 61 `.MP4` videos + 83 `.JPG` stills | 34,320 video frames (180–930/vid) | `1920×1080` MP4 (59.94 fps), `1280×720` JPG, 8-bit RGB | **Unaligned separate takes** (see §3) | No | No | **Clean takes usable with temporal rain synthesis; real rain takes are NOT pixel-aligned** |
| **IRDE Augmented** | `DRDO_DATA_08-10_augmented/` | Extracted (derived) | 120 MP4 pairs (20 base × 6 augs) | 13,200 paired frames | `1280×720` MP4 (30 fps), 8-bit RGB | 15 real pairs **pseudo-paired/unaligned**; 5 synth pairs aligned | No | No | **Only 5 `synth_scene` base sets are pixel-aligned** |
| **IRDE Multispectral Real** | `DRDO_real/` | Extracted | 24 seqs (CCD:6, MWIR:8, SNIR:4, SWIR:6) | 19,242 `.jpg` (8,245 / 3,548 / 2,182 / 5,267) | `224×224` 3-ch `.jpg` (8-bit `uint8`) | **No (unpaired real-world)** | No | No | **No (domain evaluation / self-sup only)** |
| **Custom Simulation** | `01_lighting_conditions/`, `02_weather_severity/`, `03_spatial_perspectives/` | Extracted | 10 condition folders × 4 weather (`gt`, `rain`, `mist`, `fog`) | 128 PNGs/variant (5,120 PNGs total) | `1280×720` RGB `.png` (8-bit `uint8`) | Yes (`ground_truth/`) | Derivable (`rain - gt`) | No | **Yes (1 shared DRDO scene source across all 10 conditions)** |

---

## 3. Critical Scientific & Integrity Findings

1. **Incomplete `video_rain_data_cvpr2018.zip` Archive:**
   - The file is **6,776,684,243 bytes** (~6.31 GiB) and lacks an End-of-Central-Directory (`PK\x05\x06`) record; it is corrupted/truncated after byte `6,400,528,595` (94.45%).
   - Streaming local zip headers (`PK\x03\x04`) cleanly recovers **33,271 entries**: 100% of `frames_heavy_train_JPEG` (190/190), `frames_heavy_test_JPEG` (25/25), `frames_light_test_JPEG` (25/25), and **159/190** complete videos (+1 partial video `159`) of `frames_light_train_JPEG`. Videos `129..158` (30 train videos) of `RainSynLight25` are missing/corrupted.
   - The 6 `.mat` files in `video_rain_data_cvpr2018/` are exact MD5 duplicates of `MS-CSC-Rain-Streak-Removal-master/.../input/*.mat`, meaning `video_rain_data_cvpr2018.zip` has **not** yet been extracted.

2. **Unextracted `SPAC-SupplementaryMaterials-master` (NTURain):**
   - All 71 `.rar` archives (`Dataset_Training_Synthetic`, `Dataset_Testing_Synthetic`, `Dataset_Testing_RealRain`) pass `tar -tf` integrity checks with 0 errors and must be extracted into `processed_data/` before use.

3. **Exact Clean-Scene Overlap (`RainMotion` $\leftrightarrow$ `NTURain`):**
   - Verified `mean_abs_diff = 0.0000` between `RainMotion/Train_GT/t1_GT/00001.jpg` and `SPAC/.../t1_GT.rar`, and between `RainMotion/Test_GT/a1_GT/00001.jpg` and `SPAC/.../a1_GT.rar`.
   - **Rule:** Never put `t1..t8` in validation/test when training on `RainMotion/Train`, and never treat `RainMotion` + `NTURain` as independent scene sources.

4. **IRDE `DRDO_DATA_08-10` & `DRDO_DATA_08-10_augmented` Alignment Warning:**
   - The 15 "real_scene_pairs" in `build_augmented_video_dataset.py` (e.g., `C0003.MP4` 870f vs `C0004.MP4` 480f) are **separate recordings of the same static rain chamber**, NOT pixel-aligned frame pairs (`MAE = 7.54–12.05`, `corr = 0.90–0.94`, visible camera angle shift, floor wetness difference, and foreground objects present in one video but not the other, e.g. bicycle wheel in `C0004.MP4`).
   - **Action:** Do **NOT** use the 15 pseudo-paired real chamber takes for pixel-wise L1 supervised training! Only use verified clean IRDE clips (with our RDD-Net motion-consistent temporal rain synthesis) for paired supervised training, and keep real IRDE rainy videos for unpaired/qualitative/self-supervised evaluation.

5. **Custom Simulation (`01_lighting_conditions`, `02_weather_severity`, `03_spatial_perspectives`) Scene Overlap & Temporal Structure:**
   - Visual and correlation inspection (`corr = 0.951–0.99999` across `standard_daylight`, `golden_dusk`, `light_intensity`, `wide_view`) confirms **all 10 condition folders share the same 128 base clean frames** sourced from the DRDO chamber dataset.
   - Consecutive frame diffs (`|f[t+1] - f[t]|` $\approx 11.8–24.8$) indicate coarse sampling/jumps rather than smooth 30/60fps temporal continuity; verify temporal window smoothness before feeding 7-frame sequences.

6. **`DRDO_real` Multispectral Characteristics (CCD, MWIR, SNIR, SWIR):**
   - All 24 sequences (19,242 frames) are `224×224` 8-bit `.jpg` **unpaired** real-world videos.
   - `MWIR`, `SNIR`, and `SWIR` are grayscale thermal/IR imagery stored as 3-channel JPEG (`Cr_std ≈ 0.96–1.40`) with **black padding borders, a central crosshair reticle, and colored HUD/OSD telemetry text** at the bottom (`MW WH RET Y AGC`, `SW WH RET Y AGC`). Preprocessing must crop/mask HUD borders or evaluate carefully so OSD text is not treated as rain/background signal.

---

## 4. Comparison Against Official RDD-Net Implementation & Paper

| Item | ECCV 2022 Paper | Official GitHub (`wangshauitj/RDD-Net`) | Current Local Workspace (`RDD-Net-main/`) |
|---|---|---|---|
| **Residual blocks (`n_resblock`)** | 2 ResBlocks + 3×3 Conv (Sec. 4.1) — *Wait: paper Sec. 5 claims 30.64 MB params, which matches `n_resblock=3` (30.69 MB, 8.05M params) vs `n_resblock=2` (21.12 MB, 5.54M params)* | `main.py`: `n_resblock=2`<br>`eval_derain.py`: `n_resblock=3` (inconsistent!) | `main.py`: `n_resblock=2` (all 4 checkpoints in `weights/` have 84 keys = `n_resblock=2`) |
| **Loss function** | $\mathcal{L}_{total} = \mathcal{L}_B + \mathcal{L}_S + \mathcal{L}_M$ (all $L_1$) | `main.py` line 106 has bug `tmp_loss = loss + e_r_loss + e_m_loss` where `e_r_loss` is detached `.data` accumulator! | `main.py` removed $\mathcal{L}_S$ and $\mathcal{L}_M$ completely (`_propose_RDDNet_wo_rmLoss`) |
| **Batch size > 1 bug** | `batch_size = 8` | `rdd.py` line 149 `out_attn[:, o, :, :]` crashes when `B > 1` | Fixed in local `rdd.py` (`out_attn[:, o:o+1, :, :]`) + added Xavier init on decoupling/output heads |
| **Weight decay** | `0.00005` (`5e-5`) | Omitted in `optim.Adam(...)` | Omitted in `optim.Adam(...)` |
| **DataLoader `RainMotion` GT path** | Train (`Train_GT`) & Test (`Test_GT`) | `dataset.py` line 158 hardcodes `'data/RainMotion/Test_GT/'` | Identical to official `dataset.py`; `main.py` bypassed it with `DRDOAugmentedVideoDataset` |
| **DT residual subtraction** | Eq. 5: $B_i = I_t - \text{conv}([F_i, S_i, M_i])$ | `rdd.py` lines 136-140: sequential subtraction `b = x - b_F` then `b = tmp[-1] - b_F` | Same as official `rdd.py` |
