"""Verify the exported ONNX decoders reproduce the PyTorch model.

For each decoder, the real per-frame latent is run through both the full
PyTorch model and the exported ONNX (via onnxruntime); the script reports the
max vertex error.

The export graph itself is exact - export_unity.py's torch-parity gate is
0.00. onnxruntime's LSTM kernel differs slightly from PyTorch's (a few e-5
CPU-vs-CPU here; up to a few e-3 when the model runs on GPU), so the tolerance
below leaves comfortable headroom.

    python scripts/verify_onnx.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

try:
    import onnxruntime as ort
except ImportError:
    print("ERROR: onnxruntime is not installed. Run:  pip install onnxruntime")
    sys.exit(1)

SRC = Path(__file__).resolve().parent.parent
CKPT_DIR = SRC / "lstm_attn_pca_model" / "checkpoints"
ONNX_DIR = SRC / "lstm_attn_pca_model" / "onnx"
DATA_DIR = SRC / "npy_files" / "Paladin"
sys.path.insert(0, str(SRC))

from data.loading import load_animations_from_folders          # noqa: E402
from models import load_checkpoint                              # noqa: E402

ACTIONS = ["Walk", "Jump", "Turn", "LookOverShoulder"]
# the one-hot slots are reversed (Walk is the LAST element), so that these
# vectors match the channel order the Categories decoder was actually trained with.
CATEGORY_VECTORS = {
    "Walk":             [0.0, 0.0, 0.0, 1.0],
    "Jump":             [0.0, 0.0, 1.0, 0.0],
    "Turn":             [0.0, 1.0, 0.0, 0.0],
    "LookOverShoulder": [1.0, 0.0, 0.0, 0.0],
}
TOL = 1e-2  # loose enough for onnxruntime's LSTM drift, tight enough to catch a real regression
device = torch.device("cpu")


def extract_latent(model, bone, first):
    T = bone.shape[1]
    enc_out, _ = model.encoder(bone)
    fp = model.encoder_firstPose(first).unsqueeze(1).expand(-1, T, -1)
    return model.attention(enc_out, fp)


def build_inputs(anim):
    bone = anim.bones_matrices.float().unsqueeze(0)
    first = anim.rest_pose.float().unsqueeze(0)
    return bone, first


def check(name, full, onnx_out):
    if np.isnan(onnx_out).any() or np.isinf(onnx_out).any():
        print(f"  FAIL  {name:26s} ONNX output has NaN/Inf")
        return False
    diff = float(np.max(np.abs(full.cpu().numpy() - onnx_out)))
    ok = diff < TOL
    print(f"  {'PASS' if ok else 'FAIL'}  {name:26s} max|delta|={diff:.2e}")
    return ok


def main() -> int:
    all_anims = load_animations_from_folders(str(DATA_DIR), device)
    results = []

    print("=== per-action decoders ===")
    for action in ACTIONS:
        model = load_checkpoint(str(CKPT_DIR / f"best_model_{action}.pth"), device)
        model.eval()
        bone, first = build_inputs(all_anims[action][0])
        with torch.no_grad():
            full = model(bone, first)
            latent = extract_latent(model, bone, first)
        sess = ort.InferenceSession(
            str(ONNX_DIR / f"decoder_{action}.onnx"), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(["mesh_vertices"], {"latent_input": latent.numpy()})[0]
        results.append(check(action, full, onnx_out))

    print("\n=== categories decoder ===")
    model = load_checkpoint(str(CKPT_DIR / "best_model_Categories.pth"), device)
    model.eval()
    sess = ort.InferenceSession(
        str(ONNX_DIR / "decoder_Categories.onnx"), providers=["CPUExecutionProvider"])
    for action in ACTIONS:
        bone, first = build_inputs(all_anims[action][0])
        cat = torch.tensor(CATEGORY_VECTORS[action]).unsqueeze(0)
        with torch.no_grad():
            full = model(bone, first, cat)
            latent = extract_latent(model, bone, first)
        onnx_out = sess.run(
            ["mesh_vertices"],
            {"latent_input": latent.numpy(), "category_input": cat.numpy()})[0]
        results.append(check(f"Categories/{action}", full, onnx_out))

    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} passed (tol {TOL})")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
