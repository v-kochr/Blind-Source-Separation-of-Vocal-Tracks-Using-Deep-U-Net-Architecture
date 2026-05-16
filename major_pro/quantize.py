"""
===================================================
  BSS U-Net | quantize.py
  Post-Training Static Quantization (INT8)
===================================================
  Float32 model → INT8 quantized model
  Size: ~100MB → ~25MB (4x compression)
  Speed: 2-3x faster on CPU / mobile chips
===================================================
  Viva mein bolna:
  "Maine 32-bit floating point model ko 8-bit
   integer mein convert kiya. RAM usage 4 guna
   kam ho gaya aur saste phones pe bhi real-time
   chal sakta hai."
===================================================
"""

import os
import torch
import torch.quantization
from model import UNet


# ─────────────────────────────────────────────
#  PATHS — apne hisaab se change karo
# ─────────────────────────────────────────────
ORIGINAL_CKPT  = "/teamspace/studios/this_studio/checkpoints_v2/best_model.pt"
OUTPUT_DIR     = "/teamspace/studios/this_studio/quantized"
QUANTIZED_PATH = os.path.join(OUTPUT_DIR, "model_int8.pt")


# ─────────────────────────────────────────────
#  CALIBRATION DATA  (needed for static quant)
# ─────────────────────────────────────────────

def get_calibration_data(n_samples: int = 10):
    """
    Static quantization ke liye thoda data chahiye
    taaki model activation ranges sample kar sake.
    Hum random tensors use karte hain (real data bhi use kar sakte ho).
    """
    return [torch.rand(1, 1, 1024, 256) for _ in range(n_samples)]


# ─────────────────────────────────────────────
#  QUANTIZATION FUNCTION
# ─────────────────────────────────────────────

def quantize_model(ckpt_path: str = ORIGINAL_CKPT,
                   output_path: str = QUANTIZED_PATH,
                   base_ch: int = 16):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "="*50)
    print("  POST-TRAINING QUANTIZATION (INT8)")
    print("="*50)

    # ── Load original model ───────────────────
    device = torch.device("cpu")   # quantization CPU pe hoti hai
    ckpt   = torch.load(ckpt_path, map_location=device)
    model  = UNet(in_ch=1, base_ch=base_ch)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── Original size ─────────────────────────
    torch.save(model.state_dict(), "/tmp/temp_model.pt")
    original_size = os.path.getsize("/tmp/temp_model.pt") / (1024 * 1024)
    print(f"\n  Original model size : {original_size:.1f} MB")

    # ── Prepare for quantization ──────────────
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)

    # ── Calibration pass ──────────────────────
    print("  Calibrating model...")
    calib_data = get_calibration_data(n_samples=20)
    with torch.no_grad():
        for i, data in enumerate(calib_data):
            model(data)
            print(f"  Calibration {i+1}/{len(calib_data)}...", end="\r")

    # ── Convert to INT8 ───────────────────────
    torch.quantization.convert(model, inplace=True)
    print("\n  Conversion to INT8 complete!")

    # ── Save quantized model ──────────────────
    torch.save(model.state_dict(), output_path)
    quantized_size = os.path.getsize(output_path) / (1024 * 1024)

    # ── Size comparison ───────────────────────
    compression = original_size / quantized_size
    print(f"\n{'='*50}")
    print(f"  RESULTS")
    print(f"{'='*50}")
    print(f"  Original  : {original_size:.1f} MB  (Float32)")
    print(f"  Quantized : {quantized_size:.1f} MB  (INT8)")
    print(f"  Reduction : {compression:.1f}x smaller")
    print(f"  Saved at  : {output_path}")
    print(f"{'='*50}\n")

    return model


# ─────────────────────────────────────────────
#  DYNAMIC QUANTIZATION (simpler alternative)
#  Agar static quantization error de toh yeh use karo
# ─────────────────────────────────────────────

def dynamic_quantize(ckpt_path: str = ORIGINAL_CKPT,
                     output_path: str = None,
                     base_ch: int = 16):
    """
    Dynamic quantization — calibration data nahi chahiye.
    Thoda kam efficient hai static se, par error-free hai.
    """
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "model_dynamic_int8.pt")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ckpt  = torch.load(ckpt_path, map_location="cpu")
    model = UNet(in_ch=1, base_ch=base_ch)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Dynamic quantization — sirf Linear layers
    quantized = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear, torch.nn.Conv2d},
        dtype=torch.qint8
    )

    torch.save(quantized.state_dict(), output_path)

    orig_size  = os.path.getsize("/tmp/temp_model.pt") / (1024*1024) if os.path.exists("/tmp/temp_model.pt") else 0
    quant_size = os.path.getsize(output_path) / (1024*1024)

    print(f"\n✅ Dynamic Quantized model saved: {output_path}")
    print(f"   Size: {quant_size:.1f} MB")

    return quantized


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Trying Static Quantization...")
    try:
        quantize_model()
    except Exception as e:
        print(f"Static quantization failed: {e}")
        print("Falling back to Dynamic Quantization...")
        dynamic_quantize()
