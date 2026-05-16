"""
===================================================
  BSS U-Net | data_pipeline.py  (v2 — Augmentation)
  ECE Final Year Major Project
===================================================
  Changes from v1:
  - Added AudioAugmenter class
  - 3 augmentation types: pitch shift, time stretch,
    random gain
  - Augmentation only on TRAIN split, not val/test
  - get_dataloader() accepts augment=True/False flag
===================================================
"""

import os
import random
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────────
SR          = 22_050        # sample rate (Hz)
N_FFT       = 2_048         # STFT window size
HOP_LENGTH  = 512           # STFT hop
N_FREQ      = N_FFT // 2 + 1  # 1025 frequency bins
SEGMENT_SEC = 6.0           # segment length in seconds
OVERLAP_SEC = 3.0           # overlap between segments


# ──────────────────────────────────────────────────
#  AUDIO AUGMENTATION
# ──────────────────────────────────────────────────
class AudioAugmenter:
    """
    Applies random augmentations to mixture + vocals pair.

    Why augmentation?
    -----------------
    MUSDB18 has only 100 training tracks.
    Augmentation creates variations:
      100 tracks × ~5 augmented versions = ~500 effective samples

    3 augmentation types:
    1. Pitch Shift  — same song, different key
                      Model learns key-invariant features
    2. Time Stretch — same song, different speed
                      Model learns tempo-invariant features
    3. Random Gain  — same song, different volume
                      Model learns amplitude-invariant features

    IMPORTANT: Same augmentation applied to BOTH
               mixture and vocals to keep them aligned!
    """

    def __init__(self,
                 pitch_shift_range: float = 2.0,   # semitones
                 time_stretch_range: float = 0.1,  # ±10%
                 gain_range: float = 0.3,           # ±30%
                 p_pitch: float = 0.5,
                 p_stretch: float = 0.5,
                 p_gain: float = 0.8):
        """
        p_* = probability of applying each augmentation
        """
        self.pitch_range   = pitch_shift_range
        self.stretch_range = time_stretch_range
        self.gain_range    = gain_range
        self.p_pitch       = p_pitch
        self.p_stretch     = p_stretch
        self.p_gain        = p_gain

    def __call__(self,
                 mixture: np.ndarray,
                 vocals: np.ndarray) -> tuple:
        """
        mixture, vocals : 1D numpy arrays, same length, SR=22050
        returns         : augmented (mixture, vocals) — same length
        """

        # ── 1. Pitch Shift ──────────────────────
        if random.random() < self.p_pitch:
            n_steps = random.uniform(-self.pitch_range,
                                      self.pitch_range)
            mixture = librosa.effects.pitch_shift(
                          mixture, sr=SR, n_steps=n_steps)
            vocals  = librosa.effects.pitch_shift(
                          vocals,  sr=SR, n_steps=n_steps)

        # ── 2. Time Stretch ─────────────────────
        if random.random() < self.p_stretch:
            rate = random.uniform(1.0 - self.stretch_range,
                                  1.0 + self.stretch_range)
            mixture = librosa.effects.time_stretch(mixture, rate=rate)
            vocals  = librosa.effects.time_stretch(vocals,  rate=rate)

            # After stretch lengths might differ slightly — trim
            min_len = min(len(mixture), len(vocals))
            mixture = mixture[:min_len]
            vocals  = vocals[:min_len]

        # ── 3. Random Gain ──────────────────────
        if random.random() < self.p_gain:
            gain    = random.uniform(1.0 - self.gain_range,
                                     1.0 + self.gain_range)
            mixture = mixture * gain
            vocals  = vocals  * gain

        return mixture, vocals


# ──────────────────────────────────────────────────
#  DSP HELPERS
# ──────────────────────────────────────────────────
def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Load and resample audio to mono float32."""
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio.astype(np.float32)


def compute_spectrogram(audio: np.ndarray):
    """
    Returns:
      magnitude : [N_FREQ, T]  float32
      phase     : [N_FREQ, T]  complex64  (unit complex)
    """
    stft      = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude = np.abs(stft).astype(np.float32)
    phase     = stft / (magnitude + 1e-8)
    return magnitude, phase


def log_magnitude(mag: np.ndarray) -> np.ndarray:
    """Log-amplitude compression (matches human hearing)."""
    return np.log1p(mag)


def normalize_spectrogram(log_mag: np.ndarray):
    """
    Per-sample min-max normalization → [0, 1]
    Returns (normalized, min_val, max_val) for denormalization.
    """
    mn = log_mag.min()
    mx = log_mag.max()
    if mx - mn < 1e-8:
        return np.zeros_like(log_mag), mn, mx
    return (log_mag - mn) / (mx - mn), mn, mx


def denormalize_spectrogram(norm: np.ndarray,
                             mn: float,
                             mx: float) -> np.ndarray:
    return norm * (mx - mn) + mn


# ──────────────────────────────────────────────────
#  DATASET
# ──────────────────────────────────────────────────
class MUSDB18Dataset(Dataset):
    """
    PyTorch Dataset for MUSDB18 / MUSDB18-HQ.

    Folder structure expected:
        root_dir/
          train/
            Track Name/
              mixture.wav
              vocals.wav
          test/
            Track Name/
              mixture.wav
              vocals.wav

    Each audio file is segmented into SEGMENT_SEC-second
    chunks with OVERLAP_SEC overlap.

    augment=True → applies AudioAugmenter on-the-fly
                   (only use for train split!)
    """

    def __init__(self,
                 root_dir: str,
                 split: str = "train",
                 segment_sec: float = SEGMENT_SEC,
                 augment: bool = False):

        self.split        = split
        self.segment_len  = int(segment_sec * SR)
        self.augment      = augment
        self.augmenter    = AudioAugmenter() if augment else None

        split_dir = os.path.join(root_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}")

        # Build index of (mixture_path, vocals_path, start_sample)
        self.segments = []
        tracks = sorted(os.listdir(split_dir))

        for track in tracks:
            track_dir = os.path.join(split_dir, track)
            mix_path  = os.path.join(track_dir, "mixture.wav")
            voc_path  = os.path.join(track_dir, "vocals.wav")

            if not (os.path.isfile(mix_path) and
                    os.path.isfile(voc_path)):
                continue

            # Get audio length without loading full file
            duration = librosa.get_duration(path=mix_path, sr=SR)
            total_samples = int(duration * SR)

            hop = self.segment_len - int(OVERLAP_SEC * SR)
            start = 0
            while start + self.segment_len <= total_samples:
                self.segments.append((mix_path, voc_path, start))
                start += hop

        print(f"[Dataset] split={split}  |  "
              f"{len(self.segments)} spectrogram segments found"
              f"{'  [AUGMENTATION ON]' if augment else ''}")

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int):
        mix_path, voc_path, start = self.segments[idx]
        end = start + self.segment_len

        # Load audio segment
        mix_audio = load_audio(mix_path)[start:end]
        voc_audio = load_audio(voc_path)[start:end]

        # Pad if last segment is short
        if len(mix_audio) < self.segment_len:
            mix_audio = np.pad(mix_audio,
                               (0, self.segment_len - len(mix_audio)))
            voc_audio = np.pad(voc_audio,
                               (0, self.segment_len - len(voc_audio)))

        # ── Augmentation (train only) ────────────
        if self.augment and self.augmenter is not None:
            mix_audio, voc_audio = self.augmenter(mix_audio, voc_audio)
            
            # 🚨 THE FIX: Force lengths back to exactly segment_len after stretching!
            mix_audio = librosa.util.fix_length(mix_audio, size=self.segment_len)
            voc_audio = librosa.util.fix_length(voc_audio, size=self.segment_len)

        # ── Spectrogram ──────────────────────────
        mix_mag, _ = compute_spectrogram(mix_audio)
        voc_mag, _ = compute_spectrogram(voc_audio)

        mix_log = log_magnitude(mix_mag)
        voc_log = log_magnitude(voc_mag)

        # Normalize using mixture stats (same scale for both)
        mix_norm, mn, mx = normalize_spectrogram(mix_log)
        voc_norm, _,  _  = normalize_spectrogram(voc_log)

        # ── To tensor [1, F, T] ──────────────────
        mix_tensor = torch.from_numpy(mix_norm).unsqueeze(0)   # [1,F,T]
        voc_tensor = torch.from_numpy(voc_norm).unsqueeze(0)   # [1,F,T]

        assert mix_tensor.shape == voc_tensor.shape, \
            f"Shape mismatch: {mix_tensor.shape} vs {voc_tensor.shape}"
        assert mix_tensor.ndim == 3, \
            f"Expected 3D tensor [C,F,T], got {mix_tensor.ndim}D"

        return mix_tensor, voc_tensor


# ──────────────────────────────────────────────────
#  DATALOADER FACTORY
# ──────────────────────────────────────────────────
def get_dataloader(root_dir: str,
                   split: str,
                   batch_size: int = 8,
                   num_workers: int = 2,
                   augment: bool = False) -> DataLoader:
    """
    augment=True  → data augmentation ON  (use for train split only)
    augment=False → no augmentation       (use for val/test)
    """
    dataset = MUSDB18Dataset(root_dir,
                             split=split,
                             augment=augment)

    shuffle = (split == "train")

    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=shuffle,
                      num_workers=num_workers,
                      pin_memory=True,
                      drop_last=(split == "train"))


# ──────────────────────────────────────────────────
#  QUICK SMOKE TEST
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "./musdb18hq"
    print(f"Testing with root: {root}")

    for split in ["train", "test"]:
        augment = (split == "train")
        dl = get_dataloader(root, split,
                            batch_size=4,
                            augment=augment)
        mix, voc = next(iter(dl))
        print(f"\n  split={split}")
        print(f"  mix shape : {list(mix.shape)}")
        print(f"  voc shape : {list(voc.shape)}")
        print(f"  mix range : [{mix.min():.3f}, {mix.max():.3f}]")
        assert mix.ndim == 4, "Expected [B,C,F,T]"
        assert mix.shape == voc.shape
        print(f"  ✅ OK")

    print("\nAll checks passed!")
