"""
===================================================
  BSS U-Net | Module 3: Training Script
  ECE Final Year Major Project
===================================================
  • L1 Loss on masked spectrogram vs ground truth
  • Tracks train + val loss per epoch
  • Only 2 checkpoint files kept on disk:
      best_model.pt  — best val loss ever
      last_model.pt  — most recent epoch (for resume)
  • Auto-resumes from last_model.pt on restart
  • Colab-friendly: progress bar via tqdm
===================================================
"""

import os
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from data_pipeline import get_dataloader
from model import UNet, count_parameters


# ─────────────────────────────────────────────
#  HYPERPARAMETERS
# ─────────────────────────────────────────────
CONFIG = {
    "root_dir"       : "/teamspace/studios/this_studio/musdb18hq",
    "checkpoint_dir" : "/teamspace/studios/this_studio/checkpoints",
    "batch_size"     : 8,
    "num_epochs"     : 50,
    "lr"             : 1e-3,
    "weight_decay"   : 1e-5,
    "segment_sec"    : 6.0,
    "num_workers"    : 2,
    "base_ch"        : 16,
    "loss_type"      : "L1",
}


# ─────────────────────────────────────────────
#  LOSS FUNCTION
# ─────────────────────────────────────────────

def get_loss_fn(loss_type: str = "L1") -> nn.Module:
    if loss_type == "L1":
        return nn.L1Loss()
    elif loss_type == "MSE":
        return nn.MSELoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# ─────────────────────────────────────────────
#  SAVE CHECKPOINT HELPER
# ─────────────────────────────────────────────

def save_checkpoint(path, model, optimizer, epoch, val_loss, cfg):
    torch.save({
        "epoch"      : epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "val_loss"   : val_loss,
        "config"     : cfg,
    }, path)


# ─────────────────────────────────────────────
#  SINGLE EPOCH
# ─────────────────────────────────────────────

def run_epoch(model, loader, loss_fn, optimizer, device, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss = 0.0

    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        pbar = tqdm(loader, desc="  Train" if is_train else "  Val  ", leave=False)
        for mix, voc in pbar:
            mix = mix.to(device)
            voc = voc.to(device)

            mask        = model(mix)
            vocals_pred = mask * mix
            loss        = loss_fn(vocals_pred, voc)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


# ─────────────────────────────────────────────
#  MAIN TRAINING FUNCTION
#  Auto-resumes from last_model.pt if found.
#  Fresh start if no checkpoints exist.
# ─────────────────────────────────────────────

def train(cfg: dict = CONFIG):

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*50}")
    print(f"  Device : {device}")
    print(f"  Loss   : {cfg['loss_type']}")
    print(f"{'='*50}\n")

    # ── Data ──────────────────────────────────
    train_loader = get_dataloader(cfg["root_dir"], split="train",
                                   batch_size=cfg["batch_size"],
                                   num_workers=cfg["num_workers"],
                                   segment_seconds=cfg["segment_sec"])

    val_loader   = get_dataloader(cfg["root_dir"], split="test",
                                   batch_size=cfg["batch_size"],
                                   num_workers=cfg["num_workers"],
                                   segment_seconds=cfg["segment_sec"])

    # ── Model ─────────────────────────────────
    model = UNet(in_ch=1, base_ch=cfg["base_ch"]).to(device)
    print(f"Trainable params : {count_parameters(model):,}\n")

    # ── Optimizer & Scheduler ─────────────────
    optimizer = Adam(model.parameters(),
                     lr=cfg["lr"],
                     weight_decay=cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    loss_fn   = get_loss_fn(cfg["loss_type"])

    best_ckpt_path = os.path.join(cfg["checkpoint_dir"], "best_model.pt")
    last_ckpt_path = os.path.join(cfg["checkpoint_dir"], "last_model.pt")

    # ── AUTO RESUME from last_model.pt ────────
    if os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        start_epoch   = ckpt["epoch"] + 1
        best_val_loss = ckpt["val_loss"]
        print(f"✅ AUTO-RESUMED from last_model.pt")
        print(f"   Saved epoch   : {ckpt['epoch']}")
        print(f"   Val loss      : {best_val_loss:.4f}")
        print(f"   Continuing    : epoch {start_epoch} → {cfg['num_epochs']}\n")
    else:
        start_epoch   = 1
        best_val_loss = float("inf")
        print("🆕 No checkpoint found — Starting fresh\n")

    # ── Epoch Loop ────────────────────────────
    history = {"train": [], "val": []}

    for epoch in range(start_epoch, cfg["num_epochs"] + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, loss_fn,
                                optimizer, device, is_train=True)
        val_loss   = run_epoch(model, val_loader, loss_fn,
                                optimizer, device, is_train=False)

        scheduler.step(val_loss)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{cfg['num_epochs']}]  "
              f"Train: {train_loss:.4f}  |  Val: {val_loss:.4f}  |  "
              f"Time: {elapsed:.1f}s")

        # ── Always overwrite last_model.pt ────
        # Used for resume — always reflects latest epoch
        save_checkpoint(last_ckpt_path, model, optimizer, epoch, val_loss, cfg)
        print(f"  💾 last_model.pt updated  (epoch {epoch})")

        # ── Save best_model.pt only on improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(best_ckpt_path, model, optimizer,
                            epoch, best_val_loss, cfg)
            print(f"  ✅ best_model.pt updated  (val_loss = {best_val_loss:.4f})")

    print(f"\n🎉 Training complete!  Best val loss: {best_val_loss:.4f}")
    print(f"   best_model.pt → {best_ckpt_path}")
    print(f"   last_model.pt → {last_ckpt_path}")
    return history


# ─────────────────────────────────────────────
#  ENTRY POINT
#  Just run:  python train.py
#  last_model.pt found  →  auto resume
#  Not found            →  fresh start
# ─────────────────────────────────────────────

if __name__ == "__main__":
    history = train(CONFIG)