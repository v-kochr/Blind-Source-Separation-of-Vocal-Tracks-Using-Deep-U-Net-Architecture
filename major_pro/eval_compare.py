"""
===================================================
  BSS U-Net | eval_compare.py
  Baseline vs Optimized Model — SDR Comparison
===================================================
  Yeh script do models compare karti hai:
  1. Purana model (L1 Loss)        — baseline
  2. Naya model (Multi-Scale Loss) — optimized

  Metrics:
  - SDR  (Source-to-Distortion Ratio)
  - SI-SDR (Scale-Invariant SDR)
  - Model size comparison
===================================================
  Viva mein bolna:
  "Humne quantitatively prove kiya ki Multi-Scale
   Spectral Loss se SDR X dB improve hua aur
   artifacts noticeably kam hue."
===================================================
"""

import os
import numpy as np
import torch
import librosa
import soundfile as sf
from tqdm import tqdm

from model import UNet
from data_pipeline import (SR, N_FFT, HOP_LENGTH,
                            compute_spectrogram,
                            normalize_spectrogram,
                            denormalize_spectrogram)


# ─────────────────────────────────────────────
#  PATHS — apne hisaab se update karo
# ─────────────────────────────────────────────
BASELINE_CKPT  = "/teamspace/studios/this_studio/checkpoints/best_model.pt"
OPTIMIZED_CKPT = "/teamspace/studios/this_studio/checkpoints_v2/best_model.pt"
MUSDB_TEST_DIR = "/teamspace/studios/this_studio/musdb18hq/test"
RESULTS_DIR    = "/teamspace/studios/this_studio/major_pro/eval_results"


# ─────────────────────────────────────────────
#  LOAD MODEL HELPER
# ─────────────────────────────────────────────

def load_model(ckpt_path: str, base_ch: int = 16, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = UNet(in_ch=1, base_ch=base_ch).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device


# ─────────────────────────────────────────────
#  SEPARATE ONE TRACK
# ─────────────────────────────────────────────

def separate_track(model, mix_audio: np.ndarray, device) -> np.ndarray:
    """Run model on full audio, return estimated vocals."""
    CHUNK = SR * 10   # 10 second chunks

    # Pad to multiple of CHUNK
    remainder = len(mix_audio) % CHUNK
    if remainder:
        mix_audio = np.concatenate([mix_audio, np.zeros(CHUNK - remainder)])

    vocals_out = np.zeros_like(mix_audio)
    n_chunks   = len(mix_audio) // CHUNK

    for i in range(n_chunks):
        chunk = mix_audio[i*CHUNK : (i+1)*CHUNK]

        log_mag, phase = compute_spectrogram(chunk)
        norm_mag, mn, mx = normalize_spectrogram(log_mag)

        inp  = torch.FloatTensor(norm_mag).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            mask = model(inp).squeeze().cpu().numpy()

        vocal_norm   = mask * norm_mag
        vocal_logmag = denormalize_spectrogram(vocal_norm, mn, mx)

        mag_linear = np.expm1(vocal_logmag)
        stft       = mag_linear * np.exp(1j * phase)
        v_audio    = librosa.istft(stft, hop_length=HOP_LENGTH, n_fft=N_FFT)

        out_len = min(len(v_audio), CHUNK)
        vocals_out[i*CHUNK : i*CHUNK + out_len] = v_audio[:out_len]

    return vocals_out


# ─────────────────────────────────────────────
#  SDR METRICS
# ─────────────────────────────────────────────

def compute_si_sdr(reference: np.ndarray,
                   estimate: np.ndarray,
                   eps: float = 1e-8) -> float:
    reference = reference - reference.mean()
    estimate  = estimate  - estimate.mean()
    alpha     = (np.dot(estimate, reference) + eps) / (np.dot(reference, reference) + eps)
    proj      = alpha * reference
    noise     = estimate - proj
    return float(10 * np.log10((np.dot(proj, proj) + eps) / (np.dot(noise, noise) + eps)))


def compute_sdr(reference: np.ndarray,
                estimate: np.ndarray,
                eps: float = 1e-8) -> float:
    noise = estimate - reference
    return float(10 * np.log10((np.dot(reference, reference) + eps) / (np.dot(noise, noise) + eps)))


# ─────────────────────────────────────────────
#  MAIN COMPARISON
# ─────────────────────────────────────────────

def compare_models(n_tracks: int = 5):
    """
    MUSDB18 test set ke first n_tracks par
    dono models compare karo.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n" + "="*60)
    print("  BASELINE vs OPTIMIZED — SDR Comparison")
    print("="*60)

    # ── Load both models ──────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}\n")

    baseline_model,  _ = load_model(BASELINE_CKPT,  device=device)
    optimized_model, _ = load_model(OPTIMIZED_CKPT, device=device)

    # ── Model sizes ───────────────────────────
    baseline_size  = os.path.getsize(BASELINE_CKPT)  / (1024*1024)
    optimized_size = os.path.getsize(OPTIMIZED_CKPT) / (1024*1024)

    # ── Get test tracks ───────────────────────
    tracks = sorted(os.listdir(MUSDB_TEST_DIR))[:n_tracks]

    baseline_sdrs  = []
    optimized_sdrs = []
    baseline_sisdrs  = []
    optimized_sisdrs = []

    for track_name in tqdm(tracks, desc="Evaluating tracks"):
        track_dir = os.path.join(MUSDB_TEST_DIR, track_name)
        mix_path  = os.path.join(track_dir, "mixture.wav")
        voc_path  = os.path.join(track_dir, "vocals.wav")

        if not (os.path.exists(mix_path) and os.path.exists(voc_path)):
            continue

        mix_audio = librosa.load(mix_path, sr=SR, mono=True)[0]
        ref_audio = librosa.load(voc_path, sr=SR, mono=True)[0]

        # Separate with both models
        base_vocals = separate_track(baseline_model,  mix_audio.copy(), device)
        opt_vocals  = separate_track(optimized_model, mix_audio.copy(), device)

        # Trim to same length as reference
        min_len     = min(len(ref_audio), len(base_vocals), len(opt_vocals))
        ref_audio   = ref_audio[:min_len]
        base_vocals = base_vocals[:min_len]
        opt_vocals  = opt_vocals[:min_len]

        # Compute metrics
        baseline_sdrs.append(compute_sdr(ref_audio, base_vocals))
        optimized_sdrs.append(compute_sdr(ref_audio, opt_vocals))
        baseline_sisdrs.append(compute_si_sdr(ref_audio, base_vocals))
        optimized_sisdrs.append(compute_si_sdr(ref_audio, opt_vocals))

        print(f"  {track_name[:30]:<30} | "
              f"Baseline SDR: {baseline_sdrs[-1]:+.2f} | "
              f"Optimized SDR: {optimized_sdrs[-1]:+.2f}")

    # ── Final Summary ─────────────────────────
    avg_base_sdr  = np.mean(baseline_sdrs)
    avg_opt_sdr   = np.mean(optimized_sdrs)
    avg_base_sisdr = np.mean(baseline_sisdrs)
    avg_opt_sisdr  = np.mean(optimized_sisdrs)

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS ({len(baseline_sdrs)} tracks)")
    print(f"{'='*60}")
    print(f"  {'Metric':<20} {'Baseline':>12} {'Optimized':>12} {'Improvement':>12}")
    print(f"  {'-'*56}")
    print(f"  {'SDR (dB)':<20} {avg_base_sdr:>12.2f} {avg_opt_sdr:>12.2f} {avg_opt_sdr - avg_base_sdr:>+12.2f}")
    print(f"  {'SI-SDR (dB)':<20} {avg_base_sisdr:>12.2f} {avg_opt_sisdr:>12.2f} {avg_opt_sisdr - avg_base_sisdr:>+12.2f}")
    print(f"  {'Model Size (MB)':<20} {baseline_size:>12.1f} {optimized_size:>12.1f} {'same':>12}")
    print(f"{'='*60}\n")

    # ── Save results to file ──────────────────
    results_path = os.path.join(RESULTS_DIR, "comparison.txt")
    with open(results_path, "w") as f:
        f.write(f"BSS U-Net: Baseline vs Optimized\n")
        f.write(f"Tracks evaluated: {len(baseline_sdrs)}\n\n")
        f.write(f"Avg SDR    — Baseline: {avg_base_sdr:.2f} dB | Optimized: {avg_opt_sdr:.2f} dB | Improvement: {avg_opt_sdr - avg_base_sdr:+.2f} dB\n")
        f.write(f"Avg SI-SDR — Baseline: {avg_base_sisdr:.2f} dB | Optimized: {avg_opt_sisdr:.2f} dB | Improvement: {avg_opt_sisdr - avg_base_sisdr:+.2f} dB\n")

    print(f"  Results saved → {results_path}")

    return {
        "baseline_sdr"   : avg_base_sdr,
        "optimized_sdr"  : avg_opt_sdr,
        "improvement_sdr": avg_opt_sdr - avg_base_sdr,
    }


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Sirf 5 tracks evaluate karo (fast)
    # n_tracks badhao zyada accurate results ke liye
    results = compare_models(n_tracks=5)
