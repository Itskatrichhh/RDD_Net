# RDD-Net Multi-Dataset Training & Generalization Implementation Plan

## 1. Key Findings Driving the Plan

1. **Architecture & Official Code Discrepancies (`rdd.py`, `main.py`, `eval_derain.py`, `dataset.py`):**
   - `n_resblock=2` (21.12 MB, 84 keys) matches `main.py` and existing `weights/*.pth`, whereas `eval_derain.py` uses `n_resblock=3` (30.69 MB, 104 keys — matching the paper's "30.64 MB" claim). We will preserve `rdd.py` and make `n_resblock` configurable (`2` for checkpoint compatibility / `3` for full-capacity ablation).
   - `official/main.py` had a bug (`tmp_loss = loss + e_r_loss + e_m_loss` where `e_r_loss`/`e_m_loss` were detached `.data` accumulators), and `local/main.py` removed $\mathcal{L}_S$ and $\mathcal{L}_M$ entirely. Stage 1 will implement the paper's exact Eq. 3 supervision: $\mathcal{L}_{total} = \mathcal{L}_B + \mathcal{L}_S + \mathcal{L}_M$ (with configurable weights, default `1.0, 1.0, 1.0`).
   - `local/rdd.py` fixed `out_attn[:, o:o+1, :, :]` (required for `B > 1`) and added `xavier_uniform_(gain=0.01)` on decoupling/output heads; both will be documented.
   - `dataset.py` hardcodes `'data/RainMotion/Test_GT/'` and returns `float64` `tar_motion`; we will implement clean, leak-free dataset loaders in `data_pipeline/` without modifying original datasets.

2. **Hardware & GPU Contention:**
   - RTX 2000 Ada (16 GB VRAM) uses `2.75 GB` at `B=1` (`128×128`, 7 frames, fp32), so `B=8` fp32 exceeds 16 GB VRAM and triggers WDDM TDR timeouts (compounded by `Kryptex.exe` saturating GPU at 100% / 80–84°C).
   - **Solution:** Pause background GPU apps (`Kryptex.exe`), use `batch_size=2` or `4` with `grad_accum` to match effective `batch_size=8`, and validate AMP fp16 stability before enabling mixed precision.

3. **Dataset Readiness & Scientific Guardrails:**
   - **Original datasets stay untouched.** All extractions/preprocessing go into `d:\mindurownbusiness\RDD-Net-main\processed_data\`.
   - **`video_rain_data_cvpr2018.zip`:** Stream-extract intact entries into `processed_data/RainSynComplex25/` (190/190 train, 25/25 test) and `processed_data/RainSynLight25/` (159/190 complete train, 25/25 test; IDs `129..158` missing due to archive truncation at 6.40/6.78 GB).
   - **`SPAC-SupplementaryMaterials-master` (NTURain):** Extract all 71 `.rar` archives via `tar` into `processed_data/NTURain/`. Enforce strict scene-level split alignment with `RainMotion` (`t1..t8` train only, `a1..b4` test only) to prevent source-scene leakage.
   - **IRDE (`DRDO_DATA_08-10` & `DRDO_DATA_08-10_augmented`):** Exclude the 15 pseudo-paired real chamber takes (`C0003/C0004`, etc.) from pixel-wise supervised L1 batches because they are unaligned separate recordings (`MAE=7.5–12.3`). Use clean IRDE videos (`C0007`, `C0014`, `C0022`, `C0030`, `C0042`, etc.) with our RDD-Net motion-consistent temporal rain generator.
   - **Custom Simulation (`01/02/03`):** Treat all 10 conditions as 1 shared scene source (prevent over-sampling/leakage across train/val).
   - **`DRDO_real` (`CCD`, `MWIR`, `SNIR`, `SWIR`):** Unpaired real-world multispectral evaluation & domain-generalization benchmark; handle black borders + OSD telemetry bar (`MW WH RET Y AGC` / `SW WH RET Y AGC`) and modality-aware normalization (luma/channel-preserving for IR modalities).

---

## 2. Execution Phases (Awaiting Approval Before Stage 1 Full Training)

1. **Preprocessing & Extraction (`processed_data/`):**
   - Extract `SPAC` `.rar` archives (`NTURain`) and intact `video_rain_data_cvpr2018.zip` splits (`RainSynComplex25`, `RainSynLight25`).
   - Build unified YAML-driven dataset index & leak-free sequence-level train/val/test manifests (tracking `dataset_id`, `scene_id`, `modality`, `rain_level`, `supervision_type`).
2. **Modular Pipeline Scaffolding (`configs/`, `data_pipeline/`, `synthetic/`, `training/`, `evaluation/`):**
   - Implement `RDD-Net` trainer with exact Eq. 3 loss ($\mathcal{L}_B + \mathcal{L}_S + \mathcal{L}_M$), `Adam(lr=1e-4, weight_decay=5e-5)`, gradient accumulation (`effective_bs=8`), checkpoint resumption, CSV/TensorBoard logging, and per-domain validation.
   - Implement RDD-Net Eq. 2 temporal synthetic rain generator (`I_t = B_t + (S_{t-1} ⊕ M_{t-1→t}) + R_t`) producing aligned `(B_t, I_t, S_t, M_t, metadata)` across light/medium/heavy/dense rain, lighting conditions, camera motions, and IR/CCD sensor noise/contrast characteristics.
3. **Stage 1 — Original RDD-Net Baseline Reproduction:**
   - Train on `RainMotion` (500 epochs; target paper benchmark: PSNR `31.82 dB` / SSIM `0.9423`), plus verify `RainSynLight25` / `RainSynComplex25` / `NTURain` protocols.
   - Validate before proceeding to any architectural or loss modifications.
4. **Stage 2 — Balanced Multi-Dataset & Domain-Aware Training:**
   - Initialize from best Stage 1 checkpoint.
   - Configure weighted/domain-aware batch sampler (initial proportions: RainMotion 35%, Custom Sim + aligned IRDE synth 25%, RainSynLight25 + RainSynComplex25 25%, NTURain 15% — deduplicating shared `t1..t8` scenes).
   - Run controlled ablations `E1..E8` + individual loss ablations (temporal consistency, edge preservation, modality consistency).
5. **Stage 3 — Multispectral & Real-World Domain Generalization + Final Report:**
   - Evaluate across `CCD`, `MWIR`, `SNIR`, `SWIR` (`DRDO_real`), `SPAC RealRain`, and unseen simulation sequences using PSNR/SSIM/MAE/MSE (where GT exists) and temporal consistency / warping error / visual & edge metrics (for unpaired real-world & multispectral data).
   - Generate dataset-wise, camera-wise, and rain-intensity-wise tables, visual comparisons, and final research report.
