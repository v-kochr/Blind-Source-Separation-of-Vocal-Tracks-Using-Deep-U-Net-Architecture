"""
===================================================
  BSS U-Net | model.py  (v2 — Attention Gates)
  ECE Final Year Major Project
===================================================
  Changes from v1:
  - Added AttentionGate class
  - Skip connections now use attention-weighted
    encoder features instead of raw concat
  - Same parameter count in encoder/decoder,
    small addition only in attention modules
===================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F   # <--- YE LINE ADD KAR
# ──────────────────────────────────────────────────
#  HELPER: count trainable parameters
# ──────────────────────────────────────────────────
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ──────────────────────────────────────────────────
#  ATTENTION GATE
# ──────────────────────────────────────────────────
class AttentionGate(nn.Module):
    """
    Attention Gate for skip connections.

    What it does (simple explanation):
    -----------------------------------
    Two signals come in:
      g = decoder signal  → "Main kya dhundh raha hoon?"
                            (decoder already partially knows
                             where vocals are)
      x = encoder signal  → "Yeh sab features hain"
                            (raw encoder features — everything)

    Attention gate computes a weight map [0,1] for every
    time-frequency bin in x:
      weight ≈ 1.0  →  vocal region   → keep
      weight ≈ 0.0  →  non-vocal region → suppress

    Result: decoder gets FILTERED encoder features,
            not raw everything.

    Architecture:
      W_g  : 1×1 conv  on g  (reduce channels)
      W_x  : 1×1 conv  on x  (reduce channels)
      add  → ReLU
      psi  : 1×1 conv  → sigmoid  → attention map  [0,1]
      out  : x * attention_map
    """

    def __init__(self, F_g: int, F_x: int, F_int: int):
        """
        F_g   : channels in decoder signal g
        F_x   : channels in encoder signal x
        F_int : intermediate channels (usually F_x // 2)
        """
        super().__init__()

        # Transform decoder signal
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )

        # Transform encoder signal
        self.W_x = nn.Sequential(
            nn.Conv2d(F_x, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )

        # Compute attention map
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()          # output in [0, 1]
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        g : decoder feature map   [B, F_g, H, W]
        x : encoder feature map   [B, F_x, H, W]
        returns attended x        [B, F_x, H, W]
        """
        g1 = self.W_g(g)          # [B, F_int, H, W]
        x1 = self.W_x(x)          # [B, F_int, H, W]

        # Combine and activate
        combined = self.relu(g1 + x1)          # [B, F_int, H, W]

        # Attention map — one channel, same spatial size
        attention = self.psi(combined)         # [B, 1, H, W]

        # Weight encoder features
        return x * attention                   # [B, F_x, H, W]


# ──────────────────────────────────────────────────
#  ENCODER BLOCK
# ──────────────────────────────────────────────────
class EncoderBlock(nn.Module):
    """
    Strided Conv2d  →  BatchNorm  →  LeakyReLU
    stride=2 halves spatial dimensions (H and W)
    """

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 4, stride: int = 2,
                 padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch,
                      kernel_size=kernel_size,
                      stride=stride,
                      padding=padding,
                      bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ──────────────────────────────────────────────────
#  DECODER BLOCK
# ──────────────────────────────────────────────────
class DecoderBlock(nn.Module):
    """
    ConvTranspose2d  →  BatchNorm  →  ReLU  →  (optional Dropout)
    stride=2 doubles spatial dimensions
    in_ch includes concatenated skip-connection channels
    """

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 4, stride: int = 2,
                 padding: int = 1, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch,
                               kernel_size=kernel_size,
                               stride=stride,
                               padding=padding,
                               bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ──────────────────────────────────────────────────
#  U-NET WITH ATTENTION GATES
# ──────────────────────────────────────────────────
class UNet(nn.Module):
    """
    2-D U-Net for magnitude-spectrogram masking.

    Input  : [B, 1,      F, T]   normalised log-magnitude
    Output : [B, 1,      F, T]   soft ratio mask  ∈ (0, 1)

    Encoder path  : 5 strided-conv blocks  (halve H,W each time)
    Bottleneck    : plain conv block
    Decoder path  : 5 transposed-conv blocks (double H,W each time)
    Skip connections : AttentionGate filters encoder features
                       before concatenation with decoder features

    base_ch controls width:
      base_ch=16  →  4.2 M params   (default, best SDR)
      base_ch=32  →  16.7 M params  (overfits on MUSDB18)
    """

    def __init__(self, in_ch: int = 1, base_ch: int = 16):
        super().__init__()
        b = base_ch                     # shorthand

        # ── Encoder ──────────────────────────────
        self.enc1 = EncoderBlock(in_ch,  b)        # /2
        self.enc2 = EncoderBlock(b,      b * 2)    # /4
        self.enc3 = EncoderBlock(b * 2,  b * 4)    # /8
        self.enc4 = EncoderBlock(b * 4,  b * 8)    # /16
        self.enc5 = EncoderBlock(b * 8,  b * 16)   # /32

        # ── Bottleneck ───────────────────────────
        # ── Bottleneck ───────────────────────────
        # FIX 1: Bottleneck must double the channels from 16b to 32b
        self.bottleneck = EncoderBlock(b * 16, b * 32)

        # ── Attention Gates ───────────────────────
        self.att5 = AttentionGate(F_g=b * 16, F_x=b * 16, F_int=b * 8)
        self.att4 = AttentionGate(F_g=b * 8,  F_x=b * 8,  F_int=b * 4)
        self.att3 = AttentionGate(F_g=b * 4,  F_x=b * 4,  F_int=b * 2)
        self.att2 = AttentionGate(F_g=b * 2,  F_x=b * 2,  F_int=b)
        self.att1 = AttentionGate(F_g=b,      F_x=b,      F_int=b // 2)

        # ── Decoder ──────────────────────────────
        # FIX 2: Correcting the input channels based on concatenation math
        
        # dec5 takes bottleneck (32b) -> outputs 16b
        self.dec5 = DecoderBlock(b * 32, b * 16,  dropout=0.5)
        
        # dec4 takes concat of d5(16b) + e5(16b) = 32b -> outputs 8b
        self.dec4 = DecoderBlock(b * 32, b * 8,   dropout=0.5)
        
        # dec3 takes concat of d4(8b) + e4(8b) = 16b -> outputs 4b
        self.dec3 = DecoderBlock(b * 16, b * 4,   dropout=0.5)
        
        # dec2 takes concat of d3(4b) + e3(4b) = 8b -> outputs 2b
        self.dec2 = DecoderBlock(b * 8,  b * 2)
        
        # dec1 takes concat of d2(2b) + e2(2b) = 4b -> outputs b
        self.dec1 = DecoderBlock(b * 4,  b)

        # ── Final mask layer ─────────────────────
        # FIX 3: final takes concat of d1(b) + e1(b) = 2b
        self.final = nn.Sequential(
            nn.ConvTranspose2d(b * 2, in_ch,  
                               kernel_size=4,
                               stride=2,
                               padding=1),
            nn.Sigmoid()        # mask ∈ (0, 1)
        )

    # ── Forward ──────────────────────────────────
    # ── Forward ──────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, 1, F, T]  normalised log-magnitude spectrogram
        returns mask of same shape
        """
        # --- THE FIX: Pad to multiples of 32 ---
        orig_h, orig_w = x.shape[2], x.shape[3]
        
        # Calculate how much padding is needed
        pad_h = (32 - (orig_h % 32)) % 32
        pad_w = (32 - (orig_w % 32)) % 32
        
        # Apply padding (left, right, top, bottom)
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        # ---------------------------------------

        # Encoder 
        e1 = self.enc1(x)           
        e2 = self.enc2(e1)          
        e3 = self.enc3(e2)          
        e4 = self.enc4(e3)          
        e5 = self.enc5(e4)          

        # Bottleneck
        bn = self.bottleneck(e5)    

        # ⬇️⬇️⬇️ PASTE YOUR CODE HERE ⬇️⬇️⬇️
        # Decoder
        d5 = self.dec5(bn)                                          
        d5 = F.interpolate(d5, size=(e5.shape[2], e5.shape[3]), mode='bilinear', align_corners=False) # FIX
        e5_att = self.att5(g=d5, x=e5)             
        d5 = torch.cat([d5, e5_att], dim=1)         

        d4 = self.dec4(d5)
        d4 = F.interpolate(d4, size=(e4.shape[2], e4.shape[3]), mode='bilinear', align_corners=False) # FIX
        e4_att = self.att4(g=d4, x=e4)
        d4 = torch.cat([d4, e4_att], dim=1)

        d3 = self.dec3(d4)
        d3 = F.interpolate(d3, size=(e3.shape[2], e3.shape[3]), mode='bilinear', align_corners=False) # FIX
        e3_att = self.att3(g=d3, x=e3)
        d3 = torch.cat([d3, e3_att], dim=1)

        d2 = self.dec2(d3)
        d2 = F.interpolate(d2, size=(e2.shape[2], e2.shape[3]), mode='bilinear', align_corners=False) # FIX
        e2_att = self.att2(g=d2, x=e2)
        d2 = torch.cat([d2, e2_att], dim=1)

        d1 = self.dec1(d2)
        d1 = F.interpolate(d1, size=(e1.shape[2], e1.shape[3]), mode='bilinear', align_corners=False) # FIX
        e1_att = self.att1(g=d1, x=e1)
        d1 = torch.cat([d1, e1_att], dim=1)
        # ⬆️⬆️⬆️ END OF PASTED CODE ⬆️⬆️⬆️

        # Final mask
        mask = self.final(d1)       

        # --- THE FIX: Crop back to original input size ---
        mask = mask[:, :, :orig_h, :orig_w]
        # -------------------------------------------------

        return mask                  # [B, F_x, H_x, W_x]

# ──────────────────────────────────────────────────
#  BASELINE U-NET  (no attention gates)
#  Matches checkpoints/best_model.pt architecture
# ──────────────────────────────────────────────────
class UNetBaseline(nn.Module):
    """
    Original U-Net without attention gates.
    Matches the baseline checkpoint (checkpoints/best_model.pt).

    Skip connection pattern (offset by one):
      dec5 ← bottleneck only (no enc5 skip)
      dec4 ← dec5 + enc5
      dec3 ← dec4 + enc4
      dec2 ← dec3 + enc3
      dec1 ← dec2 + enc2
      final← dec1 + enc1
    """

    def __init__(self, in_ch: int = 1, base_ch: int = 16):
        super().__init__()
        b = base_ch

        self.enc1 = EncoderBlock(in_ch, b)
        self.enc2 = EncoderBlock(b,     b * 2)
        self.enc3 = EncoderBlock(b * 2, b * 4)
        self.enc4 = EncoderBlock(b * 4, b * 8)
        self.enc5 = EncoderBlock(b * 8, b * 16)

        # Single strided conv — no BN, no activation
        self.bottleneck = nn.Sequential(
            nn.Conv2d(b * 16, b * 16, kernel_size=4, stride=2, padding=1, bias=False)
        )

        self.dec5 = DecoderBlock(b * 16, b * 16)           # bottleneck → 256
        self.dec4 = DecoderBlock(b * 32, b * 8)            # +enc5 → 128
        self.dec3 = DecoderBlock(b * 16, b * 4)            # +enc4 → 64
        self.dec2 = DecoderBlock(b * 8,  b * 2)            # +enc3 → 32
        self.dec1 = DecoderBlock(b * 4,  b)                # +enc2 → 16

        self.final = nn.Sequential(
            nn.ConvTranspose2d(b * 2, in_ch, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = x.shape[2], x.shape[3]
        pad_h = (32 - orig_h % 32) % 32
        pad_w = (32 - orig_w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        bn = self.bottleneck(e5)

        d5 = self.dec5(bn)
        d5 = F.interpolate(d5, size=e5.shape[2:], mode='bilinear', align_corners=False)
        d5 = torch.cat([d5, e5], dim=1)

        d4 = self.dec4(d5)
        d4 = F.interpolate(d4, size=e4.shape[2:], mode='bilinear', align_corners=False)
        d4 = torch.cat([d4, e4], dim=1)

        d3 = self.dec3(d4)
        d3 = F.interpolate(d3, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)

        d2 = self.dec2(d3)
        d2 = F.interpolate(d2, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)

        d1 = self.dec1(d2)
        d1 = F.interpolate(d1, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)

        mask = self.final(d1)
        return mask[:, :, :orig_h, :orig_w]


# ──────────────────────────────────────────────────
#  QUICK SMOKE TEST
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  U-Net with Attention Gates — Smoke Test")
    print("=" * 50)

    for base_ch in [16, 32]:
        model = UNet(in_ch=1, base_ch=base_ch)
        params = count_parameters(model)

        # Dummy input — [Batch=2, Channel=1, Freq=1025, Time=259]
        x = torch.randn(2, 1, 1025, 259)
        mask = model(x)

        print(f"\n  base_ch = {base_ch}")
        print(f"  Params  : {params:,}")
        print(f"  Input   : {list(x.shape)}")
        print(f"  Output  : {list(mask.shape)}")
        assert mask.shape == x.shape, "Shape mismatch!"
        assert mask.min() >= 0.0 and mask.max() <= 1.0, "Mask out of [0,1]!"
        print(f"  Mask range : [{mask.min():.3f}, {mask.max():.3f}] ✅")

    print("\n  ALL CHECKS PASSED ✅")
