# BSS U-Net: Blind Source Separation of Vocal Tracks Using Deep U-Net Architecture

> ECE Final Year Major Project — Bharati Vidyapeeth's College of Engineering, New Delhi  
> Department of Electronics and Communication Engineering

A 2D Attention U-Net that separates **vocal tracks from music mixtures** using magnitude-spectrogram masking, trained on MUSDB18-HQ and deployed as a fully on-device **Android application**.

---

## Results

| Model | SDR | Size | Notes |
|---|---|---|---|
| Baseline U-Net (L1) | +1.66 dB | 48 MB | No attention, no augmentation |
| **Attention + Aug (MSSL)** | **+3.72 dB** | **73 MB** | **Best quality — deployed on Android** |
| Quantized INT8 | +3.72 dB | 24 MB | 3× smaller, same quality |

---

## Repository Structure

```
├── major_pro/              # Python training & inference code
│   ├── model.py            # UNet (Attention) + UNetBaseline classes
│   ├── data_pipeline.py    # STFT pipeline, dataset, normalization
│   ├── train_v3 (1).py     # Training script (Attention + Aug + MSSL)
│   ├── inference.py        # Inference on any .wav file
│   ├── export_onnx.py      # Export trained model to ONNX
│   ├── quantize.py         # INT8 quantization
│   └── eval_compare.py     # Evaluate all model variants
│
├── BSSUNetApp/             # Android application (Java, minSdk 26)
│   └── app/src/main/java/com/bssunet/app/
│       ├── MainActivity.java       # UI, file picker, playback, share
│       ├── BSSInferenceEngine.java # ONNX Runtime inference pipeline
│       ├── StftProcessor.java      # Java STFT/iSTFT (Cooley-Tukey FFT)
│       └── AudioUtils.java         # MediaCodec audio decode, WAV write
│
└── BSS_UNet_Review3.pptx   # Major Project Review 3 presentation
```

---

## Architecture

### Signal Processing Pipeline
```
Input WAV
  → Resample to 22050 Hz
  → Chunked (10 s windows)
  → STFT  (N_FFT=2048, HOP=512)  →  linear magnitude [1025 × T]
  → log1p()                       →  log magnitude
  → min-max normalize             →  [0, 1]
  → U-Net (Attention)             →  soft mask ∈ (0, 1)
  → Wiener soft mask              →  mw = m² / (m² + (1−m)² + ε)
  → mw × linear_magnitude
  → iSTFT with original phase
  → vocals.wav  +  accompaniment.wav
```

### U-Net Architecture (`base_ch=16`, 4.2M parameters)
- **Encoder**: 5× strided Conv2d (4×4, stride 2) + BatchNorm + LeakyReLU — halves spatial dims
- **Bottleneck**: EncoderBlock doubles channels to `base_ch × 32`
- **AttentionGate** on every skip connection: filters encoder features using decoder signal
- **Decoder**: 5× ConvTranspose2d + BatchNorm + ReLU + bilinear alignment
- **Final**: ConvTranspose2d → Sigmoid → mask ∈ (0, 1)

---

## Setup & Training

### Requirements
```bash
pip install torch torchaudio librosa soundfile onnx onnxruntime numpy
```

### Dataset
Download [MUSDB18-HQ](https://zenodo.org/record/3338373) and extract to:
```
/path/to/musdb18hd/
  ├── train/   (100 tracks)
  └── test/    (50 tracks)
```

### Train
```bash
cd major_pro
python "train_v3 (1).py"
# ~50 epochs, 3–4 hrs on T4 GPU
```

### Inference on any WAV file
```bash
python inference.py "input.wav" "/path/to/checkpoints_v4/best_model.pt" --output "./output"
# Auto-detects Attention UNet vs Baseline from checkpoint keys
```

### Export to ONNX
```bash
python export_onnx.py
# Outputs: exported/bss_unet.onnx
```

### Quantize to INT8
```bash
python quantize.py
# ~3× smaller, same SDR
```

---

## Android App

The app runs **fully on-device** — no internet required.

### Requirements
- Android Studio (Electric Eel or newer)
- Android device / emulator with API 26+
- `bss_unet.onnx` placed in `BSSUNetApp/app/src/main/assets/`

### Build
1. Open `BSSUNetApp/` in Android Studio
2. Sync Gradle → Run on device

### Features
- Pick any audio file (MP3, AAC, WAV, OGG)
- On-device vocal separation via ONNX Runtime 1.17.3
- In-app playback of vocals and accompaniment
- Share output files

### Key Dependencies
```gradle
implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.17.3'
```

---

## Training Configuration

```python
base_ch    = 16      # 4.2M params — best quality/size tradeoff
loss_type  = "MSSL"  # Multi-Scale Spectral Loss
augment    = True    # pitch ±2 semitones, time stretch ±10%, gain ±30%
num_epochs = 50
batch_size = 8
lr         = 1e-3
```

---

## References

1. A. Jansson et al., "Singing Voice Separation with Deep U-Net Convolutional Networks," *ISMIR*, 2017.
2. O. Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas," *MIDL*, 2018.
3. A. Défossez et al., "Music Source Separation in the Waveform Domain," *arXiv:1911.13254*, 2019.
4. A. Défossez, "Hybrid Spectrogram and Waveform Source Separation," *MDX Workshop, ISMIR*, 2021.
5. Z. Rafii et al., "MUSDB18-HQ," *Zenodo*, 2019.