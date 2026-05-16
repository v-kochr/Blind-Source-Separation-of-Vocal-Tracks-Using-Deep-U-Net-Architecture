import os
import numpy as np
import torch
import librosa
import soundfile as sf
import gradio as gr
import tempfile

from model import UNet

# ── Constants ───────────────────────────────────────────────────
SR         = 22050
N_FFT      = 2048
HOP_LENGTH = 512
CHUNK_SEC  = 10
CKPT_PATH  = "checkpoints_v4/best_model.pt"

# ── Load model once at startup ───────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    ckpt    = torch.load(CKPT_PATH, map_location=device)
    base_ch = ckpt.get("config", {}).get("base_ch", 16)
    model   = UNet(in_ch=1, base_ch=base_ch).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model

model = load_model()

# ── Inference ────────────────────────────────────────────────────
def separate(input_path: str):
    audio, _ = librosa.load(input_path, sr=SR, mono=True)

    chunk_frames = SR * CHUNK_SEC
    remainder    = len(audio) % chunk_frames
    if remainder:
        audio = np.concatenate([audio, np.zeros(chunk_frames - remainder)])

    n_chunks     = len(audio) // chunk_frames
    vocals_out   = np.zeros_like(audio)
    accomp_out   = np.zeros_like(audio)

    for i in range(n_chunks):
        chunk = audio[i * chunk_frames : (i + 1) * chunk_frames]

        stft  = librosa.stft(chunk, n_fft=N_FFT, hop_length=HOP_LENGTH)
        mag   = np.abs(stft).astype(np.float32)
        phase = stft / (mag + 1e-8)

        lm      = np.log1p(mag)
        mn, mx  = lm.min(), lm.max()
        norm    = (lm - mn) / (mx - mn + 1e-8)

        inp = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            mask = model(inp).squeeze().cpu().numpy()

        h, w = mask.shape
        mw   = mask ** 2 / (mask ** 2 + (1 - mask) ** 2 + 1e-8)

        v_audio = librosa.istft(mw * mag[:h, :w] * phase[:h, :w],
                                hop_length=HOP_LENGTH, n_fft=N_FFT)
        a_audio = librosa.istft((1 - mw) * mag[:h, :w] * phase[:h, :w],
                                hop_length=HOP_LENGTH, n_fft=N_FFT)

        out_len = min(len(v_audio), chunk_frames)
        vocals_out[i * chunk_frames : i * chunk_frames + out_len] = v_audio[:out_len]
        accomp_out[i * chunk_frames : i * chunk_frames + out_len] = a_audio[:out_len]

    orig_len   = librosa.get_duration(path=input_path)
    orig_samp  = int(orig_len * SR)
    vocals_out = vocals_out[:orig_samp]
    accomp_out = accomp_out[:orig_samp]

    tmp_v = tempfile.NamedTemporaryFile(suffix="_vocals.wav",       delete=False)
    tmp_a = tempfile.NamedTemporaryFile(suffix="_accompaniment.wav", delete=False)
    sf.write(tmp_v.name, vocals_out, SR)
    sf.write(tmp_a.name, accomp_out, SR)
    return tmp_v.name, tmp_a.name


# ── Gradio UI ────────────────────────────────────────────────────
with gr.Blocks(title="BSS U-Net — Vocal Separator") as demo:
    gr.Markdown(
        """
        # 🎵 BSS U-Net — Vocal Source Separation
        Upload any music `.wav` file and the model will separate it into:
        - **Vocals** — isolated singing voice
        - **Accompaniment** — everything else (instruments, beat)

        > Model: U-Net with Attention Gates | Trained on MUSDB18-HQ | SDR +4.05 dB
        > ⚠️ Processing takes ~1 min per 3 min of audio on CPU. Keep clips under 90 seconds for faster results.
        """
    )

    with gr.Row():
        audio_in = gr.Audio(label="Input Mixture", type="filepath")

    btn = gr.Button("Separate Vocals", variant="primary")

    with gr.Row():
        vocals_out = gr.Audio(label="Vocals")
        accomp_out = gr.Audio(label="Accompaniment")

    btn.click(fn=separate, inputs=audio_in, outputs=[vocals_out, accomp_out])

    gr.Markdown(
        """
        ---
        **ECE Final Year Major Project** | BSS U-Net
        Architecture: 5-block U-Net · AttentionGates · MSSL Loss · 6.4M params
        """
    )

if __name__ == "__main__":
    demo.launch()
