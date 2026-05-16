"""
===================================================
  BSS U-Net | Module 4: Inference Script
  ECE Final Year Major Project
===================================================
  Takes any .wav file, runs it through the trained
  U-Net and saves:
    • vocals.wav        — isolated vocals
    • accompaniment.wav — everything else
  Uses phase from original mixture (Phase-Aware
  reconstruction).
===================================================
"""

import os
import numpy as np
import librosa
import soundfile as sf
import torch

from data_pipeline import (SR, N_FFT, HOP_LENGTH,
                             compute_spectrogram,
                             log_magnitude,
                             normalize_spectrogram,
                             denormalize_spectrogram)
from model import UNet, UNetBaseline


# ─────────────────────────────────────────────
#  CHUNK SIZE  (prevent OOM on large files)
# ─────────────────────────────────────────────
CHUNK_FRAMES = SR * 10    # process 10-second windows


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def load_model(checkpoint_path: str,
               device: torch.device = None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(checkpoint_path, map_location=device)
    state  = ckpt["model_state"] if "model_state" in ckpt else ckpt
    base_ch = ckpt.get("config", {}).get("base_ch", 16)

    # Auto-detect architecture from checkpoint keys
    if any(k.startswith("att") for k in state):
        arch  = "Attention UNet"
        model = UNet(in_ch=1, base_ch=base_ch).to(device)
    else:
        arch  = "Baseline UNet"
        model = UNetBaseline(in_ch=1, base_ch=base_ch).to(device)

    print(f"[Inference] arch={arch}  base_ch={base_ch}  device={device}")
    model.load_state_dict(state)
    model.eval()
    return model, device


def spectrogram_to_audio(magnitude: np.ndarray,
                          phase: np.ndarray) -> np.ndarray:
    """
    Phase-aware iSTFT reconstruction.
    Combines estimated magnitude with original mixture phase.
    """
    # Convert back from log domain
    mag_linear = np.expm1(magnitude)   # inverse of log1p
    stft       = mag_linear * np.exp(1j * phase)
    audio      = librosa.istft(stft, hop_length=HOP_LENGTH, n_fft=N_FFT)
    return audio


def pad_audio(audio: np.ndarray, chunk: int) -> np.ndarray:
    """Pad audio to be a multiple of chunk_frames."""
    remainder = len(audio) % chunk
    if remainder != 0:
        pad_len = chunk - remainder
        audio   = np.concatenate([audio, np.zeros(pad_len)])
    return audio


# ─────────────────────────────────────────────
#  CORE INFERENCE FUNCTION
# ─────────────────────────────────────────────

def separate(input_wav: str,
             checkpoint_path: str,
             output_dir: str = "output",
             base_ch: int = 16) -> dict:
    """
    Separate vocals from a mixture wav file.

    Parameters
    ----------
    input_wav        : path to the input mixture .wav file
    checkpoint_path  : path to trained model checkpoint (.pt)
    output_dir       : folder where outputs will be saved
    base_ch          : must match the base_ch used during training

    Returns
    -------
    dict with keys 'vocals' and 'accompaniment' (file paths)
    """
    os.makedirs(output_dir, exist_ok=True)

    model, device = load_model(checkpoint_path)

    # ── 1. Load full audio ────────────────────
    print(f"[Inference] Loading: {input_wav}")
    audio = librosa.load(input_wav, sr=SR, mono=True)[0]
    print(f"[Inference] Duration: {len(audio)/SR:.1f}s  |  Samples: {len(audio)}")

    audio = pad_audio(audio, CHUNK_FRAMES)

    vocals_audio  = np.zeros_like(audio)
    accomp_audio  = np.zeros_like(audio)

    # ── 2. Process in chunks (avoids Colab OOM) ─
    n_chunks = len(audio) // CHUNK_FRAMES

    for i in range(n_chunks):
        start = i * CHUNK_FRAMES
        end   = start + CHUNK_FRAMES
        chunk = audio[start:end]

        # Spectrogram — phase is complex unit (stft/|stft|)
        raw_mag, phase = compute_spectrogram(chunk)
        log_mag = log_magnitude(raw_mag)

        # Normalize log-magnitude → [0,1]
        norm_mag, mag_min, mag_max = normalize_spectrogram(log_mag)

        # To tensor [1, 1, F, T]
        inp = torch.FloatTensor(norm_mag).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            mask = model(inp)                # [1, 1, F, T]
        mask_np = mask.squeeze().cpu().numpy()   # [F, T]

        # Crop mag/phase to mask shape (UNet ConvTranspose can drop 1 pixel)
        h, w = mask_np.shape[0], mask_np.shape[1]
        raw_mag_c = raw_mag[:h, :w]
        phase_c   = phase[:h, :w]

        # Wiener-style soft mask (matches eval_all.py pipeline, SDR +4.05 dB)
        mw = (mask_np ** 2) / (mask_np ** 2 + (1.0 - mask_np) ** 2 + 1e-8)

        # Apply directly to LINEAR magnitude, reconstruct with complex phase
        vocal_stft  = mw * raw_mag_c * phase_c
        accomp_stft = (1.0 - mw) * raw_mag_c * phase_c

        v_audio = librosa.istft(vocal_stft,  hop_length=HOP_LENGTH, n_fft=N_FFT)
        a_audio = librosa.istft(accomp_stft, hop_length=HOP_LENGTH, n_fft=N_FFT)

        # Fill into output arrays (align lengths)
        chunk_out_len = min(len(v_audio), CHUNK_FRAMES)
        vocals_audio[start : start + chunk_out_len] = v_audio[:chunk_out_len]
        accomp_audio[start : start + chunk_out_len] = a_audio[:chunk_out_len]

        print(f"  Chunk {i+1}/{n_chunks} done ✓")

    # ── 3. Trim to original length ─────────────
    orig_len    = int(librosa.get_duration(path=input_wav) * SR)
    vocals_audio = vocals_audio[:orig_len]
    accomp_audio = accomp_audio[:orig_len]

    # ── 4. Save outputs ────────────────────────
    base_name  = os.path.splitext(os.path.basename(input_wav))[0]
    vocals_path = os.path.join(output_dir, f"{base_name}_vocals.wav")
    accomp_path = os.path.join(output_dir, f"{base_name}_accompaniment.wav")

    sf.write(vocals_path, vocals_audio, SR)
    sf.write(accomp_path, accomp_audio, SR)

    print(f"\n✅ Separation complete!")
    print(f"   Vocals        → {vocals_path}")
    print(f"   Accompaniment → {accomp_path}")

    return {"vocals": vocals_path, "accompaniment": accomp_path}


# ─────────────────────────────────────────────
#  CLI / ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BSS U-Net: Separate vocals from mixture")
    parser.add_argument("input",      help="Path to input mixture .wav file")
    parser.add_argument("checkpoint", help="Path to trained model checkpoint .pt")
    parser.add_argument("--output",   default="output", help="Output directory")
    parser.add_argument("--base_ch",  type=int, default=16)
    args = parser.parse_args()

    separate(args.input, args.checkpoint,
             output_dir=args.output, base_ch=args.base_ch)
