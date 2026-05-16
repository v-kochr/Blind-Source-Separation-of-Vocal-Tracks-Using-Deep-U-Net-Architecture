# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ECE Final Year Major Project — **BSS U-Net**: a 2D U-Net that separates vocal tracks from music mixtures using magnitude-spectrogram masking. Trained on MUSDB18-HQ, outputs `_vocals.wav` and `_accompaniment.wav` for any input `.wav` file.

## Key Paths

| What | Path |
|------|------|
| Source code | `/teamspace/studios/this_studio/major_pro/` |
| Dataset | `/teamspace/studios/this_studio/musdb18hd/` (has `train/` and `test/` subdirs) |
| Best checkpoint | `/teamspace/studios/this_studio/checkpoints_v4/best_model.pt` |
| Test outputs | `/teamspace/studios/this_studio/test_outputs/` |

> **Note:** Two zip files exist (`musdb18.zip`, `musdb18hq.zip`) but the extracted dataset folder is `musdb18hd/` — always use that path.

## Common Commands

All commands run from `/teamspace/studios/this_studio/major_pro/`.

```bash
# Retrain (Attention + Augmentation + MSSL loss)
python "train_v3 (1).py"

# Inference on any .wav
python inference.py "<input.wav>" "/teamspace/studios/this_studio/checkpoints_v4/best_model.pt" --output "/teamspace/studios/this_studio/test_outputs"

# Evaluate all 3 model variants (Baseline / Attn+Aug / Quantized)
python "eval_compare (1).py"

# Quantize best model to INT8 (~4x smaller)
python quantize.py

# Export to ONNX for Android/iOS
python export_onnx.py
```

## Architecture

**Pipeline (inference):**
```
input .wav
  → librosa.stft  (N_FFT=2048, HOP=512, SR=22050)
  → np.abs()          ← linear magnitude
  → log1p()           ← log-magnitude  ⚠️ this step is critical
  → min-max normalize → [0,1]
  → UNet → soft mask [0,1]
  → mask * norm_mix   ← vocal estimate (normalized)
  → denormalize
  → expm1()           ← back to linear magnitude
  → librosa.istft with original mixture phase
  → output .wav
```

**UNet** (`model.py` / `model (1).py` — same file, both exist):
- 5 encoder blocks (strided Conv2d, BN, LeakyReLU) — halve spatial dims each step
- Bottleneck doubles channels to `base_ch * 32`
- 5 decoder blocks (ConvTranspose2d) with **AttentionGate** on every skip connection
- Final: ConvTranspose2d → Sigmoid → mask ∈ (0,1)
- `base_ch=16` → 4.2M params (best), `base_ch=32` → 16.7M (overfits)
- Forward pads input to multiples of 32, crops mask back to original size

**AttentionGate**: filters encoder skip features using decoder signal before concat. Suppresses non-vocal T-F bins in skip connections.

## Critical Bugs Fixed (do not revert)

### 1. Missing log transform in inference (`inference.py`)
`compute_spectrogram()` returns **linear** magnitude. The training pipeline applies `log_magnitude()` (log1p) before normalization. Inference must do the same — otherwise `expm1()` during reconstruction receives linear values and produces astronomically large numbers.

```python
# CORRECT — matches training
raw_mag, phase = compute_spectrogram(chunk)
log_mag = log_magnitude(raw_mag)   # ← must not be removed
norm_mag, mag_min, mag_max = normalize_spectrogram(log_mag)
```

### 2. Vocal normalization must use mixture stats (`data_pipeline.py`)
The mask learning objective is `mask * mix_norm ≈ voc_norm`. This only makes sense if both are normalized on the **same scale**. Fixed at line ~260:

```python
# CORRECT
mix_norm, mn, mx = normalize_spectrogram(mix_log)
voc_norm = (voc_log - mn) / max(mx - mn, 1e-8)   # same mn/mx as mixture

# WRONG (reverted bug) — normalizes vocals independently
# voc_norm, _, _ = normalize_spectrogram(voc_log)
```

### 3. Mask must be applied directly — no post-processing
The model was trained with `pred = mask * mix`. Inference must match:

```python
# CORRECT
vocal_norm  = mask_np * norm_mag
accomp_norm = (1.0 - mask_np) * norm_mag

# WRONG — Wiener filter + power exponent were never seen during training
# mask = torch.pow(mask, 1.5)
# mask_wiener = (mask**2) / (mask**2 + (1-mask)**2 + 1e-8)
```

## File Naming Issue

Several source files have spaces/parentheses in their names (`model (1).py`, `train_v3 (1).py`, `eval_compare (1).py`). Python cannot import these directly. A clean copy `model.py` was created for imports. When running scripts use quotes:

```bash
python "train_v3 (1).py"
```

## Training Config (train_v3)

```python
root_dir      = "/teamspace/studios/this_studio/musdb18hd"   # ← hd not hq
checkpoint_dir= "/teamspace/studios/this_studio/checkpoints_v4"
batch_size    = 8
num_epochs    = 50
lr            = 1e-3
base_ch       = 16      # proven best — do not increase to 32
loss_type     = "MSSL"  # Multi-Scale Spectral Loss (L1 + spectral at 3 scales)
augment       = True    # pitch shift ±2 semitones, time stretch ±10%, gain ±30%
```

~975 batches/epoch. Estimated time: **3–5 min/epoch on T4 GPU** (50 epochs ≈ 3–4 hrs). Training on CPU is not feasible.

## Current Results

| Model | SDR | Size |
|-------|-----|------|
| Baseline | +1.66 dB | 48 MB |
| Attn+Aug (best) | +3.72 dB | 73 MB |
| Quantized INT8 | +3.72 dB | 24 MB |

> These SDR numbers were measured with the buggy inference (missing log transform). Re-run `eval_compare (1).py` after the next retrain for accurate numbers.

## Pending Next Steps

1. **Retrain** — current `checkpoints_v4/best_model.pt` was trained before Bug 2 (vocal normalization) was fixed. Retrain with `train_v3 (1).py`.
2. **Re-evaluate** — run `eval_compare (1).py` to get accurate SDR.
3. **Overlap-add inference** — current 10s hard chunks create audible seams at boundaries. Add 50% overlap with Hann blending.
4. **Quantize + ONNX export** — run after retraining completes.
