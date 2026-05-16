"""
===================================================
  BSS U-Net | export_onnx.py
  ONNX Export for Mobile / Edge Deployment
===================================================
  Trained PyTorch model → ONNX format
  ONNX = Open Neural Network Exchange
  Kisi bhi device pe chalega:
    Android, iOS, Raspberry Pi, Jetson Nano
===================================================
  Viva mein bolna:
  "Maine model ko ONNX format mein export kiya
   jo platform-independent hai. Isse Android/iOS
   pe bhi directly deploy kar sakte hain bina
   PyTorch install kiye."
===================================================
"""

import os
import torch
import torch.onnx
from model import UNet


# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
CKPT_PATH   = "/teamspace/studios/this_studio/checkpoints_v4/best_model.pt"
OUTPUT_DIR  = "/teamspace/studios/this_studio/major_pro/exported"
ONNX_PATH   = os.path.join(OUTPUT_DIR, "bss_unet.onnx")


def export_to_onnx(ckpt_path: str = CKPT_PATH,
                   onnx_path: str = ONNX_PATH,
                   base_ch: int = 16,
                   input_shape: tuple = (1, 1, 1024, 256)):
    """
    PyTorch model ko ONNX mein convert karo.

    Parameters
    ----------
    input_shape : (batch, channel, freq_bins, time_frames)
                  Training ke saath match karna chahiye
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "="*50)
    print("  ONNX EXPORT")
    print("="*50)

    # ── Load model ────────────────────────────
    device = torch.device("cpu")
    ckpt   = torch.load(ckpt_path, map_location=device)
    model  = UNet(in_ch=1, base_ch=base_ch)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── Dummy input ───────────────────────────
    dummy_input = torch.randn(*input_shape)

    # ── Export ────────────────────────────────
    print(f"\n  Exporting to ONNX...")
    print(f"  Input shape : {input_shape}")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params    = True,
        opset_version    = 11,
        do_constant_folding = True,
        input_names      = ["mixture_spectrogram"],
        output_names     = ["vocal_mask"],
        dynamic_axes     = {
            "mixture_spectrogram": {0: "batch_size", 3: "time_frames"},
            "vocal_mask"         : {0: "batch_size", 3: "time_frames"},
        }
    )

    # ── Verify export ─────────────────────────
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("  ✅ ONNX model verified successfully!")
    except ImportError:
        print("  ⚠️  Install onnx to verify: pip install onnx")

    # ── Size comparison ───────────────────────
    pt_size   = os.path.getsize(ckpt_path) / (1024*1024)
    onnx_size = os.path.getsize(onnx_path) / (1024*1024)

    print(f"\n{'='*50}")
    print(f"  RESULTS")
    print(f"{'='*50}")
    print(f"  PyTorch (.pt) : {pt_size:.1f} MB")
    print(f"  ONNX          : {onnx_size:.1f} MB")
    print(f"  Saved at      : {onnx_path}")
    print(f"{'='*50}")
    print(f"\n  Next steps for mobile:")
    print(f"  Android → use ONNX Runtime for Android")
    print(f"  iOS     → convert to CoreML using onnx-coreml")
    print(f"  Pi/Edge → pip install onnxruntime && run directly\n")


# ─────────────────────────────────────────────
#  TORCHSCRIPT EXPORT (alternative)
# ─────────────────────────────────────────────

def export_torchscript(ckpt_path: str = CKPT_PATH,
                        base_ch: int = 16):
    """
    TorchScript — PyTorch ka native mobile format.
    Android/iOS pe PyTorch Mobile se directly chalega.
    """
    output_path = os.path.join(OUTPUT_DIR, "bss_unet_scripted.pt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ckpt  = torch.load(ckpt_path, map_location="cpu")
    model = UNet(in_ch=1, base_ch=base_ch)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scripted = torch.jit.script(model)
    scripted.save(output_path)

    size = os.path.getsize(output_path) / (1024*1024)
    print(f"✅ TorchScript model saved: {output_path}  ({size:.1f} MB)")
    return scripted


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    export_to_onnx()
    print("\nAlso exporting TorchScript...")
    try:
        export_torchscript()
    except Exception as e:
        print(f"TorchScript export failed (optional): {e}")
