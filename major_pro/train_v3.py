"""
===================================================
  BSS U-Net | train_v3.py
  Attention Gates + Data Augmentation Training
===================================================
  What's new vs train_v2.py:
  - Uses updated model.py (AttentionGate in skips)
  - Uses updated data_pipeline.py (augmentation)
  - Augmentation ON for train, OFF for val
  - Saves to checkpoints_v3/ folder
  - Auto-resume from latest checkpoint
  - Only 2 files saved: best_model.pt + latest_model.pt
===================================================
"""

import os
import glob
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from data_pipeline import get_dataloader
from model import UNet, count_parameters

# ──────────────────────────────────────────────────
#  CONFIG  —  update paths if needed
# ──────────────────────────────────────────────────
CONFIG = {
    "root_dir"       : "/teamspace/studios/this_studio/musdb18hq",
    "checkpoint_dir" : "/teamspace/studios/this_studio/checkpoints_v4",
    "batch_size"     : 8,
    "num_epochs"     : 50,
    "lr"             : 1e-3,
    "weight_decay"   : 1e-5,
    "segment_sec"    : 6.0,
    "num_workers"    : 2,
    "base_ch"        : 16,          # keep 16 — proven best
    "loss_type"      : "MSSL",      # Multi-Scale Spectral Loss
    "augment"        : True,        # Data augmentation ON
}


# ──────────────────────────────────────────────────
#  MULTI-SCALE SPECTRAL LOSS
# ──────────────────────────────────────────────────
class MultiScaleSpectralLoss(nn.Module):
    """
    Combines L1 loss with spectral losses at multiple FFT scales.

    Why:
      L1 → pixel-accurate but ignores perceptual quality
      Spectral loss at 3 scales → evaluates audio quality
      at fine (512), medium (1024), coarse (2048) resolutions

    Total = L1_weight × L1 + spectral_weight × avg(spectral losses)
    """

    def __init__(self,
                 fft_sizes=(512, 1024, 2048),
                 l1_weight: float = 1.0,
                 spectral_weight: float = 1.0):
        super().__init__()
        self.fft_sizes       = fft_sizes
        self.l1_weight       = l1_weight
        self.spectral_weight = spectral_weight

    def spectral_loss(self,
                      pred: torch.Tensor,
                      target: torch.Tensor,
                      n_fft: int) -> torch.Tensor:
        """
        Compute L1 loss between spectrograms of pred and target
        at a given FFT size. Works on flattened time axis.
        """
        # pred/target: [B, 1, F, T] → flatten to [B, F*T]
        p = pred.reshape(pred.shape[0], -1)
        t = target.reshape(target.shape[0], -1)

        # STFT on each sample
        hop = n_fft // 4
        window = torch.hann_window(n_fft).to(pred.device)

        loss = 0.0
        for i in range(p.shape[0]):
            sp = torch.stft(p[i], n_fft=n_fft, hop_length=hop,
                            window=window, return_complex=True)
            st = torch.stft(t[i], n_fft=n_fft, hop_length=hop,
                            window=window, return_complex=True)
            loss += F.l1_loss(sp.abs(), st.abs())

        return loss / p.shape[0]

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        # L1 loss
        l1 = F.l1_loss(pred, target)

        # Spectral losses at multiple scales
        spec_loss = sum(
            self.spectral_loss(pred, target, n)
            for n in self.fft_sizes
        ) / len(self.fft_sizes)

        return self.l1_weight * l1 + self.spectral_weight * spec_loss


# ──────────────────────────────────────────────────
#  ONE EPOCH
# ──────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer,
              device, train: bool) -> float:
    model.train() if train else model.eval()
    total_loss = 0.0
    tag = "Train" if train else "Val"

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        bar = tqdm(loader, desc=f"  {tag:5s}", leave=False)
        for mix, voc in bar:
            mix = mix.to(device, non_blocking=True)
            voc = voc.to(device, non_blocking=True)

            # Forward
            mask  = model(mix)
            pred  = mask * mix          # predicted vocals
            loss  = criterion(pred, voc)

            # Backward (train only)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            bar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


# ──────────────────────────────────────────────────
#  SAVE / LOAD HELPERS
# ──────────────────────────────────────────────────
def save_checkpoint(path, model, optimizer, epoch,
                    val_loss, cfg):
    torch.save({
        "epoch"       : epoch,
        "model_state" : model.state_dict(),
        "optim_state" : optimizer.state_dict(),
        "val_loss"    : val_loss,
        "config"      : cfg,
    }, path)


def load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt["epoch"], ckpt["val_loss"]


# ──────────────────────────────────────────────────
#  MAIN TRAINING FUNCTION
# ──────────────────────────────────────────────────
def train(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "cpu")
    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)

    best_ckpt   = os.path.join(cfg["checkpoint_dir"], "best_model.pt")
    latest_ckpt = os.path.join(cfg["checkpoint_dir"], "latest_model.pt")

    print("\n" + "=" * 52)
    print(f"  Device    : {device}")
    print(f"  Loss      : {cfg['loss_type']}")
    print(f"  Augment   : {cfg['augment']}")
    print(f"  Data      : {cfg['root_dir']}")
    print(f"  Saves     : {cfg['checkpoint_dir']}")
    print("=" * 52 + "\n")

    # ── Dataloaders ──────────────────────────────
    train_loader = get_dataloader(
        cfg["root_dir"], "train",
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        augment=cfg["augment"])           # ← augmentation ON

    val_loader = get_dataloader(
        cfg["root_dir"], "test",
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        augment=False)                    # ← always OFF for val

    # ── Model ────────────────────────────────────
    model = UNet(in_ch=1, base_ch=cfg["base_ch"]).to(device)
    print(f"  Trainable params : {count_parameters(model):,}\n")

    # ── Loss & Optimizer ─────────────────────────
    criterion = MultiScaleSpectralLoss(l1_weight=1.0,
                                       spectral_weight=1.0)
    optimizer = Adam(model.parameters(),
                     lr=cfg["lr"],
                     weight_decay=cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min",
                                  factor=0.5, patience=5)

    # ── Auto-Resume ──────────────────────────────
    start_epoch   = 1
    best_val_loss = float("inf")

    def try_resume(ckpt_path, label):
        """
        Safe resume — checks architecture compatibility first.
        Returns (start_epoch, best_val_loss) or None if incompatible.
        """
        if not os.path.exists(ckpt_path):
            return None
        try:
            ckpt     = torch.load(ckpt_path, map_location=device)
            saved_ch = ckpt.get("config", {}).get("base_ch", None)

            # Check base_ch compatibility
            if saved_ch is not None and saved_ch != cfg["base_ch"]:
                print(f"⚠️  {label} has base_ch={saved_ch}, "
                      f"current model base_ch={cfg['base_ch']} "
                      f"— INCOMPATIBLE, skipping.")
                return None

            # Check attention gate compatibility
            state_keys = list(ckpt["model_state"].keys())
            has_attention = any("att" in k for k in state_keys)
            if not has_attention:
                print(f"⚠️  {label} has no attention gates "
                      f"(old architecture) — INCOMPATIBLE, skipping.")
                return None

            # Compatible — load it
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optim_state"])
            epoch    = ckpt["epoch"]
            val_loss = ckpt["val_loss"]
            print(f"✅  AUTO-RESUMED from {label}")
            print(f"   Last epoch    : {epoch}")
            print(f"   Val loss      : {val_loss:.4f}")
            print(f"   Continuing    : epoch {epoch+1} "
                  f"→ {cfg['num_epochs']}\n")
            return epoch + 1, val_loss

        except Exception as e:
            print(f"⚠️  Could not load {label}: {e} — fresh start.")
            return None

    # Try latest first, then best, then fresh start
    result = try_resume(latest_ckpt, "latest_model.pt")
    if result:
        start_epoch, best_val_loss = result
    else:
        result = try_resume(best_ckpt, "best_model.pt")
        if result:
            start_epoch, best_val_loss = result
        else:
            print("🆕  Fresh start — training from scratch\n")

    # ── Training Loop ────────────────────────────
    history = {"train": [], "val": []}

    for epoch in range(start_epoch, cfg["num_epochs"] + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, criterion,
                               optimizer, device, train=True)
        val_loss   = run_epoch(model, val_loader,   criterion,
                               optimizer, device, train=False)

        scheduler.step(val_loss)
        elapsed = time.time() - t0

        history["train"].append(train_loss)
        history["val"].append(val_loss)

        print(f"Epoch [{epoch:3d}/{cfg['num_epochs']}]  "
              f"Train: {train_loss:.4f}  |  "
              f"Val: {val_loss:.4f}  |  "
              f"Time: {elapsed:.1f}s")

        # Save latest every epoch (for resume)
        save_checkpoint(latest_ckpt, model, optimizer,
                        epoch, val_loss, cfg)

        # Save best when val loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(best_ckpt, model, optimizer,
                            epoch, val_loss, cfg)
            print(f"  ✅ Best model saved  "
                  f"(val_loss = {val_loss:.4f})")

    print("\n  Training complete!")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  Checkpoints   : {cfg['checkpoint_dir']}")
    return history


# ──────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    history = train(CONFIG)