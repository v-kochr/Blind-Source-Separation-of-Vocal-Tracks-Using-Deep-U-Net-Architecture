"""
===================================================
  BSS U-Net | Universal inference.py 
  Auto-detects Baseline or Attention Model
===================================================
"""
import argparse, os
import torch
import numpy as np
import librosa
import soundfile as sf
import torch.nn as nn
import torch.nn.functional as F

SR = 22050
N_FFT = 2048
HOP_LENGTH = 512

# ── Shared Blocks ───────────────────────────────────────────────
class EncoderBlock(nn.Module):
    def __init__(self, i, o, ks=4, s=2, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(i, o, ks, s, p, bias=False),
            nn.BatchNorm2d(o),
            nn.LeakyReLU(0.2, inplace=True))
    def forward(self, x): return self.block(x)

class DecoderBlock(nn.Module):
    def __init__(self, i, o, ks=4, s=2, p=1, drop=0.0):
        super().__init__()
        L = [nn.ConvTranspose2d(i, o, ks, s, p, bias=False),
             nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        if drop > 0: L.append(nn.Dropout2d(drop))
        self.block = nn.Sequential(*L)
    def forward(self, x): return self.block(x)

class AttentionGate(nn.Module):
    def __init__(self, Fg, Fx, Fi):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(Fg, Fi, 1, bias=True), nn.BatchNorm2d(Fi))
        self.W_x = nn.Sequential(nn.Conv2d(Fx, Fi, 1, bias=True), nn.BatchNorm2d(Fi))
        self.psi = nn.Sequential(nn.Conv2d(Fi, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        return x * self.psi(self.relu(self.W_g(g) + self.W_x(x)))

# ── Architectures ───────────────────────────────────────────────
class UNetBaseline(nn.Module):
    def __init__(self, in_ch=1, base_ch=16):
        super().__init__()
        b = base_ch
        self.enc1 = EncoderBlock(in_ch, b); self.enc2 = EncoderBlock(b, b*2)
        self.enc3 = EncoderBlock(b*2, b*4); self.enc4 = EncoderBlock(b*4, b*8)
        self.enc5 = EncoderBlock(b*8, b*16)
        self.bottleneck = nn.Sequential(nn.Conv2d(b*16, b*16, 4, 2, 1, bias=False))
        self.dec5 = DecoderBlock(b*16, b*16)
        self.dec4 = DecoderBlock(b*16*2, b*8)
        self.dec3 = DecoderBlock(b*8*2, b*4)
        self.dec2 = DecoderBlock(b*4*2, b*2)
        self.dec1 = DecoderBlock(b*2*2, b)
        self.final = nn.Sequential(nn.ConvTranspose2d(b*2, in_ch, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        oh, ow = x.shape[2], x.shape[3]
        ph = (32 - oh % 32) % 32; pw = (32 - ow % 32) % 32
        if ph > 0 or pw > 0: x = F.pad(x, (0, pw, 0, ph))
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3); e5 = self.enc5(e4)
        bn = self.bottleneck(e5)
        d5 = self.dec5(bn)
        d5 = F.interpolate(d5, (e5.shape[2], e5.shape[3]), mode='bilinear', align_corners=False)
        d4 = self.dec4(torch.cat([d5, e5], 1))
        d4 = F.interpolate(d4, (e4.shape[2], e4.shape[3]), mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([d4, e4], 1))
        d3 = F.interpolate(d3, (e3.shape[2], e3.shape[3]), mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d3, e3], 1))
        d2 = F.interpolate(d2, (e2.shape[2], e2.shape[3]), mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d2, e2], 1))
        d1 = F.interpolate(d1, (e1.shape[2], e1.shape[3]), mode='bilinear', align_corners=False)
        mask = self.final(torch.cat([d1, e1], 1))
        return mask[:, :, :oh, :ow]

class UNetAttention(nn.Module):
    def __init__(self, in_ch=1, base_ch=16):
        super().__init__()
        b = base_ch
        self.enc1 = EncoderBlock(in_ch, b); self.enc2 = EncoderBlock(b, b*2)
        self.enc3 = EncoderBlock(b*2, b*4); self.enc4 = EncoderBlock(b*4, b*8)
        self.enc5 = EncoderBlock(b*8, b*16)
        self.bottleneck = EncoderBlock(b*16, b*32)
        self.att5 = AttentionGate(b*16, b*16, b*8); self.att4 = AttentionGate(b*8, b*8, b*4)
        self.att3 = AttentionGate(b*4, b*4, b*2); self.att2 = AttentionGate(b*2, b*2, b)
        self.att1 = AttentionGate(b, b, b//2)
        self.dec5 = DecoderBlock(b*32, b*16, drop=0.5); self.dec4 = DecoderBlock(b*16+b*16, b*8, drop=0.5)
        self.dec3 = DecoderBlock(b*8+b*8, b*4, drop=0.5); self.dec2 = DecoderBlock(b*4+b*4, b*2)
        self.dec1 = DecoderBlock(b*2+b*2, b)
        self.final = nn.Sequential(nn.ConvTranspose2d(b*2, in_ch, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        oh, ow = x.shape[2], x.shape[3]
        ph = (32 - oh % 32) % 32; pw = (32 - ow % 32) % 32
        if ph > 0 or pw > 0: x = F.pad(x, (0, pw, 0, ph))
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3); e5 = self.enc5(e4)
        bn = self.bottleneck(e5)
        d5 = self.dec5(bn)
        d5 = F.interpolate(d5, (e5.shape[2], e5.shape[3]), mode='bilinear', align_corners=False)
        d5 = torch.cat([d5, self.att5(g=d5, x=e5)], 1)
        d4 = self.dec4(d5)
        d4 = F.interpolate(d4, (e4.shape[2], e4.shape[3]), mode='bilinear', align_corners=False)
        d4 = torch.cat([d4, self.att4(g=d4, x=e4)], 1)
        d3 = self.dec3(d4)
        d3 = F.interpolate(d3, (e3.shape[2], e3.shape[3]), mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, self.att3(g=d3, x=e3)], 1)
        d2 = self.dec2(d3)
        d2 = F.interpolate(d2, (e2.shape[2], e2.shape[3]), mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, self.att2(g=d2, x=e2)], 1)
        d1 = self.dec1(d2)
        d1 = F.interpolate(d1, (e1.shape[2], e1.shape[3]), mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, self.att1(g=d1, x=e1)], 1)
        mask = self.final(d1)
        return mask[:, :, :oh, :ow]

# ── Auto-Loader & Inference ─────────────────────────────────────
def load_model_auto(ckpt_path, device, force_base_ch=None):
    ckpt = torch.load(ckpt_path, map_location=device)
    base_ch = force_base_ch if force_base_ch else ckpt.get('config', {}).get('base_ch', 16)
    
    keys = list(ckpt['model_state'].keys())
    has_att = any('att' in k for k in keys)
    
    if has_att:
        print(f"  [Auto-Detect] Loading Attention Model (base_ch={base_ch})")
        model = UNetAttention(1, base_ch)
    else:
        print(f"  [Auto-Detect] Loading Baseline Model (base_ch={base_ch})")
        model = UNetBaseline(1, base_ch)
        
    model.load_state_dict(ckpt['model_state'])
    return model.to(device).eval()

def separate(input_path, ckpt_path, out_dir, base_ch=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🚀 Starting Inference on device: {device}")
    
    os.makedirs(out_dir, exist_ok=True)
    file_name = os.path.basename(input_path).split('.')[0]
    
    model = load_model_auto(ckpt_path, device, base_ch)
    
    print(f"  [1/3] Loading song: {input_path}")
    audio, _ = librosa.load(input_path, sr=SR, mono=True)
    
    print("  [2/3] Processing audio...")
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft).astype(np.float32)
    phase = stft / (mag + 1e-8)
    
    lm = np.log1p(mag)
    mn, mx = lm.min(), lm.max()
    norm = (lm - mn) / (mx - mn + 1e-8)
    
    inp = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        mask = model(inp).squeeze().cpu().numpy()
        
    mw = mask**2 / (mask**2 + (1 - mask)**2 + 1e-8)
    
    print("  [3/3] Saving separated files...")
    vocals = librosa.istft(mw * mag * phase, hop_length=HOP_LENGTH)
    accompaniment = audio[:len(vocals)] - vocals
    
    v_path = os.path.join(out_dir, f"{file_name}_vocals.wav")
    a_path = os.path.join(out_dir, f"{file_name}_music.wav")
    sf.write(v_path, vocals, SR)
    sf.write(a_path, accompaniment, SR)
    
    print("\n✅ DONE! Files saved successfully:")
    print(f"🎤 Vocals: {v_path}")
    print(f"🎸 Music : {a_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Path to input audio file")
    parser.add_argument("checkpoint", help="Path to model checkpoint")
    parser.add_argument("--output", default="./separated", help="Output directory")
    parser.add_argument("--base_ch", type=int, default=None, help="Force base_ch (optional)")
    args = parser.parse_args()
    
    separate(args.input, args.checkpoint, args.output, args.base_ch)