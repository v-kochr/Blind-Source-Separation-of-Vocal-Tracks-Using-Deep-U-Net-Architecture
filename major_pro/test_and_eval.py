"""
===================================================
  BSS U-Net | Module 5: Test Run + SDR Evaluation
  ECE Final Year Major Project
===================================================
  test_run.py  — verifies pipeline works with
                 ZERO-WEIGHT model (sanity check)
  evaluate()   — computes SDR, SIR, SAR using
                 mir_eval  (great for viva!)
===================================================
"""

import numpy as np
import torch
import librosa
import soundfile as sf
import os

from model import UNet
from data_pipeline import SR, N_FFT, HOP_LENGTH, FREQ_BINS


# ─────────────────────────────────────────────
#  MODULE A: PIPELINE TEST WITH ZERO WEIGHTS
# ─────────────────────────────────────────────

def test_pipeline_zero_weights(spec_length: int = 256):
    """
    Creates a U-Net with DEFAULT (random/zero) weights,
    runs a dummy spectrogram through it, and checks:
      ✅ Output shape matches input
      ✅ Output is in [0, 1]
      ✅ Full pipeline produces an audio-like array

    If this passes → your pipeline is correctly wired.
    The output will be NOISY — that's expected!
    """
    print("=" * 50)
    print("  PIPELINE SMOKE TEST (Zero-weight model)")
    print("=" * 50)

    device = torch.device("cpu")   # run on CPU for portability
    model  = UNet(in_ch=1, base_ch=16).to(device)
    model.eval()

    # ── 1. Fake spectrogram input ──────────────
    # Shape: [B=1, C=1, F=1024, T=256]
    # Use power-of-2 for clean U-Net downsampling
    dummy_input = torch.rand(1, 1, 1024, spec_length)
    print(f"\nInput  tensor : {dummy_input.shape}")
    assert dummy_input.ndim == 4, "FAIL: Must be 4D [B, C, F, T]"

    # ── 2. Forward pass ───────────────────────
    with torch.no_grad():
        mask = model(dummy_input)

    print(f"Output tensor : {mask.shape}")
    assert mask.shape == dummy_input.shape, f"FAIL: Shape mismatch {mask.shape} vs {dummy_input.shape}"
    assert mask.min() >= 0.0 and mask.max() <= 1.0, "FAIL: Mask values outside [0,1]"

    # ── 3. Simulate masked spectrogram → audio ─
    # Use phase = 0 (as if we only have magnitude)
    mask_np   = mask.squeeze().numpy()
    input_np  = dummy_input.squeeze().numpy()
    masked_np = mask_np * input_np          # [F, T]

    # Create dummy complex STFT (phase = 0 → all real)
    mag_linear = np.expm1(masked_np * 5.0)  # rough scale
    stft       = mag_linear * np.exp(1j * np.zeros_like(mag_linear))

    # Pad to N_FFT freq bins if needed
    if stft.shape[0] < N_FFT // 2 + 1:
        pad = np.zeros((N_FFT // 2 + 1 - stft.shape[0], stft.shape[1]))
        stft = np.vstack([stft, pad])

    audio_out = librosa.istft(stft, hop_length=HOP_LENGTH, n_fft=N_FFT)

    print(f"\nOutput audio  : {audio_out.shape}  (samples)")
    assert len(audio_out) > 0, "FAIL: Audio output is empty!"

    # ── 4. Save noisy test output ──────────────
    os.makedirs("test_outputs", exist_ok=True)
    sf.write("test_outputs/pipeline_test_noisy.wav", audio_out / (np.abs(audio_out).max() + 1e-8), SR)

    print("\n✅ ALL CHECKS PASSED")
    print("   Noisy test audio saved to: test_outputs/pipeline_test_noisy.wav")
    print("   (It will sound like noise — that's correct for zero weights)\n")


# ─────────────────────────────────────────────
#  MODULE B: SDR EVALUATION
# ─────────────────────────────────────────────

def evaluate_sdr(reference_vocals_wav: str,
                  estimated_vocals_wav: str,
                  reference_mixture_wav: str = None) -> dict:
    """
    Compute BSS Eval metrics using mir_eval:
      • SDR  — Source-to-Distortion Ratio  (higher = better, aim > 6 dB)
      • SIR  — Source-to-Interference Ratio
      • SAR  — Source-to-Artifacts Ratio
      • ISR  — Image-to-Spatial Ratio

    Parameters
    ----------
    reference_vocals_wav  : ground truth isolated vocal .wav
    estimated_vocals_wav  : your model's output vocal .wav
    reference_mixture_wav : (optional) the original mixture
                            used to compute SI-SDR improvement

    Returns
    -------
    dict of metric values
    """
    try:
        import mir_eval
    except ImportError:
        print("Installing mir_eval...")
        os.system("pip install mir_eval --quiet")
        import mir_eval

    # ── Load audios ───────────────────────────
    ref, sr_r = librosa.load(reference_vocals_wav, sr=SR, mono=True)
    est, sr_e = librosa.load(estimated_vocals_wav, sr=SR, mono=True)

    # Trim to same length
    min_len = min(len(ref), len(est))
    ref     = ref[:min_len]
    est     = est[:min_len]

    # mir_eval expects shape  (n_sources, n_samples)
    ref_2d = ref[np.newaxis, :]   # [1, N]
    est_2d = est[np.newaxis, :]   # [1, N]

    # ── Compute BSS Eval ──────────────────────
    sdr, sir, sar, perm = mir_eval.separation.bss_eval_sources(ref_2d, est_2d)

    metrics = {
        "SDR" : float(sdr[0]),
        "SIR" : float(sir[0]),
        "SAR" : float(sar[0]),
    }

    # ── SI-SDR (Scale-Invariant SDR) ──────────
    si_sdr = _compute_si_sdr(ref, est)
    metrics["SI-SDR"] = si_sdr

    # ── Optional: SDRi (SDR Improvement) ──────
    if reference_mixture_wav is not None:
        mix, _ = librosa.load(reference_mixture_wav, sr=SR, mono=True)
        mix    = mix[:min_len]
        mix_2d = mix[np.newaxis, :]

        sdr_mix, _, _, _ = mir_eval.separation.bss_eval_sources(ref_2d, mix_2d)
        metrics["SDRi"] = float(sdr[0]) - float(sdr_mix[0])   # improvement

    # ── Print results ─────────────────────────
    print("\n" + "=" * 40)
    print("  BSS EVAL METRICS")
    print("=" * 40)
    for k, v in metrics.items():
        quality = ""
        if k == "SDR":
            quality = "  ← EXCELLENT" if v > 10 else ("  ← GOOD" if v > 6 else "  ← needs improvement")
        print(f"  {k:<8} : {v:+.2f} dB{quality}")
    print("=" * 40 + "\n")

    return metrics


def _compute_si_sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    """
    Scale-Invariant SDR — more robust than standard SDR.
    Formula: 10 * log10( ||alpha * ref||^2 / ||alpha * ref - est||^2 )
    """
    reference = reference - reference.mean()
    estimate  = estimate  - estimate.mean()

    alpha    = (np.dot(estimate, reference) + eps) / (np.dot(reference, reference) + eps)
    proj     = alpha * reference
    noise    = estimate - proj

    si_sdr   = 10 * np.log10((np.dot(proj, proj) + eps) / (np.dot(noise, noise) + eps))
    return float(si_sdr)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["test", "eval"], default="test")
    parser.add_argument("--ref_vocals",   help="Ground truth vocals .wav")
    parser.add_argument("--est_vocals",   help="Estimated vocals .wav")
    parser.add_argument("--mix",          help="(optional) Mixture .wav for SDRi")
    args = parser.parse_args()

    if args.mode == "test":
        test_pipeline_zero_weights()

    elif args.mode == "eval":
        if not args.ref_vocals or not args.est_vocals:
            print("ERROR: --ref_vocals and --est_vocals are required for eval mode")
        else:
            evaluate_sdr(args.ref_vocals, args.est_vocals, args.mix)
