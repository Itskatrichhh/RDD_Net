# Degraded Input vs. Stage 2 Restored Video Comparison Report

**Model Checkpoint:** `d:\mindurownbusiness\RDD-Net-main\checkpoints\stage2_multidataset\best_model.pth`  
**Comparison Scope:** Identical test/validation video frames evaluated on **Degraded Input (Rainy)** vs. **Stage 2 Restored Output**, measured against Ground Truth where available and temporal consistency everywhere.

---

## 1. Paired Datasets & Simulated Multispectral Bands (Degraded vs. Restored)

| Dataset | Modality | Rain / Condition | Degraded PSNR → Restored PSNR (Δ) | Degraded SSIM → Restored SSIM (Δ) | MAE Reduction | Edge Corr (In → Restored) | Flicker (In → Restored) |
|---|---|---|---:|---:|---:|---:|---:|
| `RainMotion_Test` | RGB | Mixed motion | `18.30 → 24.19 dB` (**`+5.89`**) | `0.6837 → 0.8318` (**`+0.1481`**) | **`-52.3%`** (`0.0963 → 0.0459`) | `0.904 → 0.931` | `0.1058 → 0.0644` |
| `RainSynLight25_Test` | RGB | Light | `22.05 → 27.05 dB` (**`+5.00`**) | `0.7310 → 0.8748` (**`+0.1439`**) | **`-16.8%`** (`0.0318 → 0.0265`) | `0.751 → 0.926` | `0.1031 → 0.0647` |
| `RainSynComplex25_Test` | RGB | Heavy + haze | `22.50 → 27.48 dB` (**`+4.98`**) | `0.7315 → 0.8667` (**`+0.1352`**) | **`-26.4%`** (`0.0380 → 0.0280`) | `0.791 → 0.924` | `0.1016 → 0.0641` |
| `NTURain_Test` | RGB | Synthetic | `28.76 → 27.45 dB` (**`-1.32`**) | `0.9127 → 0.9151` (**`+0.0024`**) | **`+76.5%`** (`0.0137 → 0.0241`) | `0.951 → 0.940` | `0.0572 → 0.0431` |
| `Custom_Simulation_Val` | RGB | Heavy + perspectives | `26.86 → 27.89 dB` (**`+1.03`**) | `0.9855 → 0.9458` (**`-0.0397`**) | **`-16.4%`** (`0.0436 → 0.0365`) | `0.997 → 0.873` | `0.0487 → 0.0442` |
| `IRDE_Synth_C0042_dense_night_pan_mwir` | MWIR | dense | `12.81 → 27.26 dB` (**`+14.45`**) | `0.1191 → 0.6579` (**`+0.5388`**) | **`-82.5%`** (`0.1881 → 0.0330`) | `0.005 → 0.005` | `0.1173 → 0.0301` |
| `IRDE_Synth_C0042_heavy_low_light_static_snir` | SNIR | heavy | `17.42 → 33.12 dB` (**`+15.71`**) | `0.2046 → 0.7482` (**`+0.5436`**) | **`-81.7%`** (`0.0850 → 0.0156`) | `0.013 → 0.043` | `0.1067 → 0.0215` |
| `IRDE_Synth_C0042_heavy_preserve_pan_rgb` | RGB | heavy | `16.01 → 32.05 dB` (**`+16.04`**) | `0.2149 → 0.7800` (**`+0.5651`**) | **`-84.0%`** (`0.1135 → 0.0181`) | `0.004 → 0.064` | `0.0962 → 0.0219` |
| `IRDE_Synth_C0042_light_preserve_static_rgb` | RGB | light | `27.69 → 41.54 dB` (**`+13.85`**) | `0.8233 → 0.9689` (**`+0.1456`**) | **`-39.0%`** (`0.0095 → 0.0058`) | `0.083 → 0.448` | `0.0227 → 0.0074` |
| `IRDE_Synth_C0042_medium_low_light_static_rgb` | RGB | medium | `22.67 → 38.94 dB` (**`+16.27`**) | `0.4803 → 0.9130` (**`+0.4327`**) | **`-78.0%`** (`0.0336 → 0.0074`) | `0.024 → 0.091` | `0.0457 → 0.0098` |
| `IRDE_Synth_C0042_medium_night_static_rgb` | RGB | medium | `19.86 → 36.76 dB` (**`+16.90`**) | `0.4936 → 0.8821` (**`+0.3885`**) | **`-79.8%`** (`0.0413 → 0.0083`) | `0.021 → 0.068` | `0.0699 → 0.0123` |
| `IRDE_Synth_C0042_medium_preserve_static_swir` | SWIR | medium | `24.33 → 37.31 dB` (**`+12.97`**) | `0.5964 → 0.8873` (**`+0.2909`**) | **`-63.0%`** (`0.0230 → 0.0085`) | `0.048 → 0.161` | `0.0412 → 0.0126` |

---

## 2. Unpaired Real-World Multispectral Cameras (`DRDO_real` — No Ground Truth)

| Camera Modality | Sequences | Input Flicker → Restored Flicker | Input Warp MSE → Restored Warp MSE |
|---|---:|---:|---:|
| `DRDO_real_CCD` | 4 | `0.02110 → 0.01791` (`-15.1%`) | `0.004124 → 0.003507` (`-15.0%`) |
| `DRDO_real_MWIR` | 4 | `0.02565 → 0.02221` (`-13.4%`) | `0.007571 → 0.006001` (`-20.7%`) |
| `DRDO_real_SNIR` | 4 | `0.04183 → 0.03937` (`-5.9%`) | `0.017392 → 0.017689` (`+1.7%`) |
| `DRDO_real_SWIR` | 4 | `0.03313 → 0.03026` (`-8.7%`) | `0.014009 → 0.013617` (`-2.8%`) |

---

## 3. Generated Side-by-Side Comparison Videos & Frame Strips

- **Side-by-side MP4 videos (`Degraded Input | Stage 2 Restored [| Ground Truth]`):** `d:\mindurownbusiness\RDD-Net-main\results\degraded_vs_restored\videos`
  - `CustomSim_heavy_severe.mp4`
  - `CustomSim_wide_view.mp4`
  - `DRDO_real_CCD_1.mp4`
  - `DRDO_real_MWIR_1.mp4`
  - `DRDO_real_SNIR_1.mp4`
  - `DRDO_real_SWIR_1.mp4`
  - `IRDE_C0042_dense_night_pan_mwir.mp4`
  - `IRDE_C0042_heavy_preserve_pan_rgb.mp4`
  - `IRDE_C0042_medium_preserve_static_swir.mp4`
  - `NTURain_a1_Rain.mp4`
  - `RainMotion_a1_Rain_01.mp4`
  - `RainMotion_a3_Rain_01.mp4`
  - `RainSynComplex25_vid1.mp4`
  - `RainSynLight25_vid1.mp4`
- **Multi-frame temporal strips (`PNG`):** `d:\mindurownbusiness\RDD-Net-main\results\degraded_vs_restored\strips`
  - `CustomSim_wide_view_strip.png`
  - `DRDO_real_CCD_1_strip.png`
  - `DRDO_real_MWIR_1_strip.png`
  - `DRDO_real_SNIR_1_strip.png`
  - `DRDO_real_SWIR_1_strip.png`
  - `IRDE_C0042_dense_night_pan_mwir_strip.png`
  - `IRDE_C0042_heavy_preserve_pan_rgb_strip.png`
  - `IRDE_C0042_medium_preserve_static_swir_strip.png`
  - `NTURain_a1_Rain_strip.png`
  - `RainMotion_a1_Rain_01_strip.png`
  - `RainSynComplex25_vid1_strip.png`
  - `RainSynLight25_vid1_strip.png`
