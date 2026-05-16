"""
===================================================
  BSS U-Net | eval_all.py  (final corrected v3)
  Baseline vs Attention+Aug vs Quantized INT8
===================================================
"""

import os, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa

BASELINE_CKPT  = "/teamspace/studios/this_studio/checkpoints/best_model.pt"
ATT_AUG_CKPT   = "/teamspace/studios/this_studio/checkpoints_v4/best_model.pt"
TEST_DIR       = "/teamspace/studios/this_studio/musdb18hq/test"
RESULTS_DIR    = "/teamspace/studios/this_studio/eval_results"
QUANTIZED_PATH = "/teamspace/studios/this_studio/checkpoints_v4/best_model_int8.pt"
os.makedirs(RESULTS_DIR, exist_ok=True)

SR=22050; N_FFT=2048; HOP_LENGTH=512

# ── Shared blocks ───────────────────────────────────────────────
class EncoderBlock(nn.Module):
    def __init__(self,i,o,ks=4,s=2,p=1):
        super().__init__()
        self.block=nn.Sequential(
            nn.Conv2d(i,o,ks,s,p,bias=False),
            nn.BatchNorm2d(o),
            nn.LeakyReLU(0.2,inplace=True))
    def forward(self,x): return self.block(x)

class DecoderBlock(nn.Module):
    def __init__(self,i,o,ks=4,s=2,p=1,drop=0.0):
        super().__init__()
        L=[nn.ConvTranspose2d(i,o,ks,s,p,bias=False),
           nn.BatchNorm2d(o),nn.ReLU(inplace=True)]
        if drop>0: L.append(nn.Dropout2d(drop))
        self.block=nn.Sequential(*L)
    def forward(self,x): return self.block(x)

# ── BASELINE U-NET ──────────────────────────────────────────────
# Exact match from checkpoint keys:
#   bottleneck.0.weight [256,256,4,4]
#   → bottleneck = nn.Sequential(Conv2d(...))  ← .0 means Sequential!
#   dec5 input = 256 (bottleneck only, no enc5 skip at dec5)
#   dec4 = dec5(256)+enc5(256)=512 → 128
#   dec3 = dec4(128)+enc4(128)=256 → 64
#   dec2 = dec3(64) +enc3(64) =128 → 32
#   dec1 = dec2(32) +enc2(32) =64  → 16
#   final= dec1(16) +enc1(16) =32  → 1
class UNetBaseline(nn.Module):
    def __init__(self,in_ch=1,base_ch=16):
        super().__init__()
        b=base_ch
        self.enc1=EncoderBlock(in_ch,b)
        self.enc2=EncoderBlock(b,b*2)
        self.enc3=EncoderBlock(b*2,b*4)
        self.enc4=EncoderBlock(b*4,b*8)
        self.enc5=EncoderBlock(b*8,b*16)

        # bottleneck.0.weight → nn.Sequential wrapping Conv2d
        self.bottleneck=nn.Sequential(
            nn.Conv2d(b*16,b*16,4,2,1,bias=False))      # [256,256,4,4] ✅

        self.dec5=DecoderBlock(b*16,    b*16)      # 256→256
        self.dec4=DecoderBlock(b*16*2,  b*8)       # 512→128
        self.dec3=DecoderBlock(b*8*2,   b*4)       # 256→64
        self.dec2=DecoderBlock(b*4*2,   b*2)       # 128→32
        self.dec1=DecoderBlock(b*2*2,   b)         # 64→16
        self.final=nn.Sequential(
            nn.ConvTranspose2d(b*2,in_ch,4,2,1),
            nn.Sigmoid())                           # 32→1

    def forward(self,x):
        e1=self.enc1(x); e2=self.enc2(e1)
        e3=self.enc3(e2); e4=self.enc4(e3)
        e5=self.enc5(e4)
        bn=self.bottleneck(e5)
        # dec5 gets only bottleneck (no enc5 skip here)
        d5=self.dec5(bn)
        d5=F.interpolate(d5,(e5.shape[2],e5.shape[3]),
                         mode='bilinear',align_corners=False)
        d4=self.dec4(torch.cat([d5,e5],1))
        d4=F.interpolate(d4,(e4.shape[2],e4.shape[3]),
                         mode='bilinear',align_corners=False)
        d3=self.dec3(torch.cat([d4,e4],1))
        d3=F.interpolate(d3,(e3.shape[2],e3.shape[3]),
                         mode='bilinear',align_corners=False)
        d2=self.dec2(torch.cat([d3,e3],1))
        d2=F.interpolate(d2,(e2.shape[2],e2.shape[3]),
                         mode='bilinear',align_corners=False)
        d1=self.dec1(torch.cat([d2,e2],1))
        d1=F.interpolate(d1,(e1.shape[2],e1.shape[3]),
                         mode='bilinear',align_corners=False)
        mask=self.final(torch.cat([d1,e1],1))
        return mask[:,:,:x.shape[2],:x.shape[3]]

# ── ATTENTION U-NET (v4) ────────────────────────────────────────
class AttentionGate(nn.Module):
    def __init__(self,Fg,Fx,Fi):
        super().__init__()
        self.W_g=nn.Sequential(nn.Conv2d(Fg,Fi,1,bias=True),nn.BatchNorm2d(Fi))
        self.W_x=nn.Sequential(nn.Conv2d(Fx,Fi,1,bias=True),nn.BatchNorm2d(Fi))
        self.psi=nn.Sequential(nn.Conv2d(Fi,1,1,bias=True),nn.BatchNorm2d(1),nn.Sigmoid())
        self.relu=nn.ReLU(inplace=True)
    def forward(self,g,x):
        return x*self.psi(self.relu(self.W_g(g)+self.W_x(x)))

class UNetAttention(nn.Module):
    def __init__(self,in_ch=1,base_ch=16):
        super().__init__()
        b=base_ch
        self.enc1=EncoderBlock(in_ch,b); self.enc2=EncoderBlock(b,b*2)
        self.enc3=EncoderBlock(b*2,b*4); self.enc4=EncoderBlock(b*4,b*8)
        self.enc5=EncoderBlock(b*8,b*16)
        self.bottleneck=EncoderBlock(b*16,b*32)
        self.att5=AttentionGate(b*16,b*16,b*8)
        self.att4=AttentionGate(b*8, b*8, b*4)
        self.att3=AttentionGate(b*4, b*4, b*2)
        self.att2=AttentionGate(b*2, b*2, b)
        self.att1=AttentionGate(b,   b,   b//2)
        self.dec5=DecoderBlock(b*32,      b*16,drop=0.5)
        self.dec4=DecoderBlock(b*16+b*16, b*8, drop=0.5)
        self.dec3=DecoderBlock(b*8 +b*8,  b*4, drop=0.5)
        self.dec2=DecoderBlock(b*4 +b*4,  b*2)
        self.dec1=DecoderBlock(b*2 +b*2,  b)
        self.final=nn.Sequential(
            nn.ConvTranspose2d(b*2,in_ch,4,2,1),nn.Sigmoid())

    def forward(self,x):
        oh,ow=x.shape[2],x.shape[3]
        ph=(32-oh%32)%32; pw=(32-ow%32)%32
        if ph>0 or pw>0: x=F.pad(x,(0,pw,0,ph))
        e1=self.enc1(x); e2=self.enc2(e1); e3=self.enc3(e2)
        e4=self.enc4(e3); e5=self.enc5(e4); bn=self.bottleneck(e5)
        d5=self.dec5(bn)
        d5=F.interpolate(d5,(e5.shape[2],e5.shape[3]),mode='bilinear',align_corners=False)
        d5=torch.cat([d5,self.att5(g=d5,x=e5)],1)
        d4=self.dec4(d5)
        d4=F.interpolate(d4,(e4.shape[2],e4.shape[3]),mode='bilinear',align_corners=False)
        d4=torch.cat([d4,self.att4(g=d4,x=e4)],1)
        d3=self.dec3(d4)
        d3=F.interpolate(d3,(e3.shape[2],e3.shape[3]),mode='bilinear',align_corners=False)
        d3=torch.cat([d3,self.att3(g=d3,x=e3)],1)
        d2=self.dec2(d3)
        d2=F.interpolate(d2,(e2.shape[2],e2.shape[3]),mode='bilinear',align_corners=False)
        d2=torch.cat([d2,self.att2(g=d2,x=e2)],1)
        d1=self.dec1(d2)
        d1=F.interpolate(d1,(e1.shape[2],e1.shape[3]),mode='bilinear',align_corners=False)
        d1=torch.cat([d1,self.att1(g=d1,x=e1)],1)
        mask=self.final(d1)
        return mask[:,:,:oh,:ow]

# ── Smart loader ────────────────────────────────────────────────
def load_model_auto(ckpt_path, device):
    ckpt    = torch.load(ckpt_path, map_location=device)
    base_ch = ckpt.get('config',{}).get('base_ch',16)
    keys    = list(ckpt['model_state'].keys())
    has_att = any('att' in k for k in keys)
    model   = UNetAttention(1,base_ch) if has_att else UNetBaseline(1,base_ch)
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    mb     = os.path.getsize(ckpt_path)/(1024*1024)
    arch   = 'Attention+Aug' if has_att else 'Baseline'
    params = sum(p.numel() for p in model.parameters())
    print(f"  ✅ {arch:20s} epoch={ckpt['epoch']:3d}  {mb:.1f}MB  {params:,}params")
    return model, mb

# ── DSP helpers ─────────────────────────────────────────────────
def separate(model, audio, device):
    stft  = librosa.stft(audio,n_fft=N_FFT,hop_length=HOP_LENGTH)
    mag   = np.abs(stft).astype(np.float32)
    phase = stft/(mag+1e-8)
    lm    = np.log1p(mag)
    mn,mx = lm.min(),lm.max()
    norm  = (lm-mn)/(mx-mn+1e-8)
    inp   = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        mask=model(inp).squeeze().cpu().numpy()
    h,w=mask.shape[0],mask.shape[1]
    mw = mask**2/(mask**2+(1-mask)**2+1e-8)
    return librosa.istft(mw*mag[:h,:w]*phase[:h,:w],hop_length=HOP_LENGTH)

def compute_sdr(ref,est):
    n=min(len(ref),len(est)); ref,est=ref[:n],est[:n]; noise=est-ref
    return 10*np.log10((np.dot(ref,ref)+1e-8)/(np.dot(noise,noise)+1e-8))

# ── Quantization ────────────────────────────────────────────────
def quantize_model(model, save_path):
    print("\n  Quantizing (Dynamic INT8)...")
    m=copy.deepcopy(model).cpu().eval()
    q=torch.quantization.quantize_dynamic(
        m,{nn.Linear,nn.Conv2d},dtype=torch.qint8)
    torch.save(q.state_dict(),save_path)
    orig_mb=os.path.getsize(ATT_AUG_CKPT)/(1024*1024)
    qmb=os.path.getsize(save_path)/(1024*1024)
    print(f"  {orig_mb:.1f}MB → {qmb:.1f}MB  ({orig_mb/qmb:.1f}x smaller) ✅")
    return q,qmb

# ── Main ────────────────────────────────────────────────────────
def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  FULL EVALUATION | device={device}")
    print(f"{'='*60}\n")

    print("► Loading models...")
    bm,bmb=load_model_auto(BASELINE_CKPT,device)
    am,amb=load_model_auto(ATT_AUG_CKPT, device)

    try:
        qm,qmb=quantize_model(am,QUANTIZED_PATH); do_q=True
    except Exception as e:
        print(f"  ⚠️  Quant skipped: {e}"); do_q=False; qmb=0

    tracks=[]
    for t in sorted(os.listdir(TEST_DIR)):
        mp=os.path.join(TEST_DIR,t,'mixture.wav')
        vp=os.path.join(TEST_DIR,t,'vocals.wav')
        if os.path.exists(mp) and os.path.exists(vp):
            tracks.append((t,mp,vp))
        if len(tracks)>=5: break

    print(f"\n► Evaluating {len(tracks)} tracks...\n")

    res={
        'Baseline':     {'sdrs':[],'mb':bmb},
        'Attn+Aug':     {'sdrs':[],'mb':amb},
    }
    if do_q: res['Quantized']=({'sdrs':[],'mb':qmb})
    cpu=torch.device('cpu')

    for tname,mp,vp in tracks:
        print(f"  ▸ {tname[:52]}")
        mix=librosa.load(mp,sr=SR,mono=True)[0]
        ref=librosa.load(vp,sr=SR,mono=True)[0]

        s=compute_sdr(ref,separate(bm,mix,device))
        res['Baseline']['sdrs'].append(s); print(f"      Baseline  : {s:+.2f} dB")

        s=compute_sdr(ref,separate(am,mix,device))
        res['Attn+Aug']['sdrs'].append(s); print(f"      Attn+Aug  : {s:+.2f} dB")

        if do_q:
            s=compute_sdr(ref,separate(qm,mix,cpu))
            res['Quantized']['sdrs'].append(s); print(f"      Quantized : {s:+.2f} dB")
        print()

    base_sdr=float(np.mean(res['Baseline']['sdrs']))
    all_sdr={n:float(np.mean(d['sdrs'])) for n,d in res.items()}
    best=max(all_sdr,key=all_sdr.get)

    print(f"\n{'='*58}")
    print(f"  FINAL RESULTS ({len(tracks)} tracks)")
    print(f"{'='*58}")
    print(f"  {'Model':<18} {'SDR':>8} {'Size':>8} {'vs Baseline':>12}")
    print(f"  {'-'*52}")
    for name,data in res.items():
        ms=all_sdr[name]; diff=ms-base_sdr
        star=' ⭐' if name==best else ''
        print(f"  {name:<18} {ms:>+8.2f}dB {data['mb']:>6.1f}MB  {diff:>+8.2f}dB{star}")
    print(f"{'='*58}")

    fp=os.path.join(RESULTS_DIR,'final_results.txt')
    with open(fp,'w') as f:
        f.write("MODEL COMPARISON RESULTS\n"+"="*40+"\n")
        for name,data in res.items():
            ms=all_sdr[name]; diff=ms-base_sdr
            f.write(f"{name}: SDR={ms:.2f}dB  Size={data['mb']:.1f}MB  "
                    f"vs_baseline={diff:+.2f}dB\n")
            for i,(t,_,_) in enumerate(tracks):
                f.write(f"  {t}: {data['sdrs'][i]:.2f}dB\n")
            f.write("\n")
    print(f"\n  Saved → {fp}\n  Done! 🎉\n")

if __name__=='__main__':
    main()
