# Multi-Domain Video Deraining & Multispectral Generalization (RDD-Net)

Reproduction, stabilization, and multi-domain generalization of **RDD-Net** (*"Rethinking Video Rain Streak Removal: A New Synthesis Model and A Deraining Network with Video Rain Prior"*, ECCV 2022) across synthetic rain benchmarks, custom environmental simulations, and real-world multispectral imagery (**RGB, CCD, MWIR, SWIR, SNIR**).

![Architecture](assets/images/slide1_architecture.png)

---

## Key Highlights

- **Faithful Architecture Reproduction + Stability Fixes:** Implemented the 7-frame recurrent Disentangling Temporal (`DT`) + Attention Recovery (`AR`) architecture predicting clean background ($B$), rain streak ($S$), and rain motion ($M$) layers, resolving batch-dimension broadcasting (`B > 1`), detached loss-accumulation bugs in the upstream codebase, and recurrent activation explosion via normalized motion supervision (`motion_scale=0.025`).
- **Physics-Inspired Temporal Rain Synthesis:** Built a motion-consistent video rain simulator following $I_t = B_t + (S_{t-1} \oplus M_{(t-1)\to t}) + R_t$ across light/medium/heavy/dense intensities, daylight/low-light/night lighting, camera panning, and simulated IR/CCD sensor profiles.
- **Leak-Free Multi-Dataset & Domain-Aware Training:** Audited `5`+ dataset sources (`RainMotion`, `RainSynLight25`, `RainSynComplex25`, `NTURain`, IRDE `DRDO_DATA_08-10`, `DRDO_real`, and Custom Simulation), preventing `RainMotion ↔ NTURain` clean-scene leakage and excluding unaligned pseudo-paired IRDE takes from pixel-wise L1 training.
- **Verified Cross-Domain Gains:** Stage 2 fine-tuning improved full-resolution restoration across unseen datasets by **+2.17 to +8.63 dB PSNR** and **+0.014 to +0.297 SSIM** while maintaining zero negative transfer on `RainMotion`.

---

## Training Progression & Visual Results

![Training Curves](assets/images/training_curves.png)

### Benchmark & Multispectral Visual Comparisons (`Input | Restored | Ground Truth | Error | Rain Map`)

| RainMotion (`24.73 dB / 0.844 SSIM`) |
|---|
| ![RainMotion](assets/images/rainmotion_eval.png) |

| RainSynComplex25 (`23.19 dB / 0.800 SSIM`) |
|---|
| ![RainSynComplex25](assets/images/rainsyncomplex_eval.png) |

| Custom Simulation Wide View (`30.66 dB / 0.949 SSIM`) |
|---|
| ![CustomSim](assets/images/custom_sim_wide_eval.png) |

| Real IRDE Multispectral (`DRDO_real CCD_3_frame_0010`: `Input` vs `RDD-Net`) |
|---|
| ![DRDO Real](assets/images/drdo_ccd3_real_eval.png) |

Side-by-side comparison `.mp4` videos are included in [`assets/demo_videos/`](assets/demo_videos/).

---

## Quantitative Benchmark Results (Degraded Input → Stage 2 Restored)

| Dataset | Modality | Degraded PSNR → Restored PSNR | Degraded SSIM → Restored SSIM | MAE Change |
|---|---|---:|---:|---:|
| `RainMotion_Test` | RGB | `18.30 → 24.19 dB` (**`+5.89`**) | `0.6837 → 0.8318` (**`+0.1481`**) | **`-52.3%`** |
| `RainSynLight25_Test` | RGB | `22.05 → 27.05 dB` (**`+5.00`**) | `0.7310 → 0.8748` (**`+0.1439`**) | **`-16.8%`** |
| `RainSynComplex25_Test` | RGB | `22.50 → 27.48 dB` (**`+4.98`**) | `0.7315 → 0.8667` (**`+0.1352`**) | **`-26.4%`** |
| `NTURain_Test` | RGB | `28.76 → 27.45 dB` (`-1.32`) | `0.9127 → 0.9151` (**`+0.0024`**) | `+76.5%` |
| `Custom_Simulation_Val` (`1280×720`) | RGB | `26.86 → 27.89 dB` (**`+1.03`**) | `0.9855 → 0.9458` (`-0.0397`) | **`-16.4%`** |
| `IRDE_Synth` (`RGB` light–heavy) | RGB | `16.01–27.69 → 32.05–41.54 dB` | `0.2149–0.8233 → 0.7800–0.9689` | **`-39.0% to -84.0%`** |
| `IRDE_Synth` (`SWIR` medium) | SWIR | `24.33 → 37.31 dB` (**`+12.97`**) | `0.5964 → 0.8873` (**`+0.2909`**) | **`-63.0%`** |
| `IRDE_Synth` (`SNIR` heavy) | SNIR | `17.42 → 33.12 dB` (**`+15.71`**) | `0.2046 → 0.7482` (**`+0.5436`**) | **`-81.7%`** |
| `IRDE_Synth` (`MWIR` dense night pan) | MWIR | `12.81 → 27.26 dB` (**`+14.45`**) | `0.1191 → 0.6579` (**`+0.5388`**) | **`-82.5%`** |

### Unpaired Real-World Multispectral Evaluation (`DRDO_real`)

| Camera Modality | Sequences | Input Flicker → Restored Flicker | Input Warp MSE → Restored Warp MSE |
|---|---:|---:|---:|
| `DRDO_real_CCD` (RGB Night) | 4 | `0.02110 → 0.01791` (`-15.1%`) | `0.004124 → 0.003507` (`-15.0%`) |
| `DRDO_real_MWIR` (Mid-Wave IR) | 4 | `0.02565 → 0.02221` (`-13.4%`) | `0.007571 → 0.006001` (`-20.7%`) |
| `DRDO_real_SWIR` (Short-Wave IR) | 4 | `0.03313 → 0.03026` (`-8.7%`) | `0.014009 → 0.013617` (`-2.8%`) |
| `DRDO_real_SNIR` (Short/Near IR) | 4 | `0.04183 → 0.03937` (`-5.9%`) | `0.017392 → 0.017689` (`+1.7%`) |

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Inference on Any Video or Frame Sequence
Using the included Stage 2 weights (`weights/stage2_best_inference.pth`, `21.2 MB`):
```bash
python infer.py --input path/to/rainy_video.mp4 --output restored_comparison.mp4 --side_by_side
```

### 3. Prepare Datasets & Train from Configs
```bash
# Extract NTURain & RainSyn archives into ./processed_data/
python data_pipeline/prepare_datasets.py

# Generate motion-consistent temporal rain sequences for clean IRDE clips
python synthetic/generate_irde_temporal_synth.py

# Stage 1: RainMotion Baseline
python training/trainer.py --config configs/baseline.yaml

# Stage 2: Multi-Dataset + Custom Simulation + Multispectral Fine-Tuning
python training/trainer.py --config configs/multi_dataset.yaml

# Full-Resolution Evaluation (PSNR, SSIM, MAE, Edge Corr, Flicker, Farneback Warp MSE)
python evaluation/evaluate_all.py --ckpt checkpoints/stage2_multidataset/best_model.pth --out_dir results/eval_stage2
```

---

## Repository Structure

```text
├── configs/                  # YAML training & sampling configurations (Stage 1 & Stage 2)
├── data_pipeline/            # Archive extraction, leak-free sequence loaders, domain-aware sampler
├── evaluation/               # PSNR/SSIM/Edge/Temporal metrics, full-res evaluator, degraded-vs-restored tools
├── models/                   # RDD-Net recurrent disentangled architecture & base blocks
├── reports/                  # Dataset audit, Stage 1/2 research report, Degraded vs Restored report, PPTX deck
├── results/                  # Verified training & evaluation CSV logs
├── synthetic/                # Motion-consistent temporal rain synthesis (RDD-Net Eq. 2)
├── training/                 # Multi-component + Sobel edge loss & AMP/grad-accum trainer
├── weights/                  # Inference-ready Stage 2 weights (stage2_best_inference.pth)
├── assets/                   # Visual comparisons, training curves, and demo MP4s
└── infer.py                  # Standalone video/frame inference CLI
```

---

## Resume Bullet Points (Ready to Copy)

- **Multi-Domain Video Deraining & Multispectral Generalization (PyTorch):** Reproduced and stabilized ECCV 2022 **RDD-Net** (7-frame recurrent disentangling temporal network predicting clean background, rain streak, and motion layers), fixing multi-batch attention broadcasting and recurrent activation instability to reach **0.83–0.95 SSIM** across standard RGB benchmarks (`RainMotion`, `RainSynLight25`, `RainSynComplex25`, `NTURain`) and high-res simulations.
- **Temporal Rain Synthesis & Leak-Free Data Engineering:** Built a motion-consistent video rain generator and audited 5+ datasets (`>17k` frames), eliminating cross-dataset scene leakage and mis-aligned IRDE recordings while boosting cross-domain performance by **+2.5 dB PSNR** on unseen benchmarks and **+12.9 to +16.9 dB PSNR** across simulated **MWIR/SWIR/SNIR/RGB** sequences; reduced temporal flicker on real unpaired **DRDO** multispectral feeds (`CCD`, `MWIR`, `SWIR`, `SNIR`) by **5.9%–15.1%**.
