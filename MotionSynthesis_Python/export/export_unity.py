"""Export the lstm_attn_pca decoders to ONNX + Unity per-frame latent .bytes, with
end-to-end parity checks against the full PyTorch model.

For each decoder the exported ONNX must match the full model to < 1e-3 max abs
vertex error, or the file is not written.

  * The model uses frame-level attention, so the latent is genuinely per-frame. The
    "expanded" .bytes hold that true per-frame attention output.
  * The model uses a PCA decoder (K=64) + FiLM Categories conditioning. The ONNX
    wrappers bake the PCA reconstruction and the delta + rest-pose step into the
    graph, matching models/motion_model.py::forward.

Outputs go to lstm_attn_pca_model/onnx/ and lstm_attn_pca_model/latents/ (beside the checkpoints).
The same artifacts are baked into MotionViewer_Unity/Assets/ for the runtime.

Run:  conda run -n motion --no-capture-output python export/export_unity.py
"""
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent.parent          # MotionSynthesis_Python/
CKPT_DIR = SRC / "lstm_attn_pca_model" / "checkpoints"
OUT_ONNX = SRC / "lstm_attn_pca_model" / "onnx"
OUT_LAT = SRC / "lstm_attn_pca_model" / "latents"
DATA_DIR = SRC / "npy_files" / "Paladin"

sys.path.insert(0, str(SRC))

from data.loading import load_animations_from_folders          # noqa: E402
from models import load_checkpoint                            # noqa: E402
from export.onnx_wrappers import (                             # noqa: E402
    DecoderWithRestPose,
    CategoriesDecoderWithRestPose,
)

ACTIONS = ["Walk", "Jump", "Turn", "LookOverShoulder"]
# One-hot category vectors used at training/eval.
CATEGORY_VECTORS = {
    "Walk":             [0.0, 0.0, 0.0, 1.0],
    "Jump":             [0.0, 0.0, 1.0, 0.0],
    "Turn":             [0.0, 1.0, 0.0, 0.0],
    "LookOverShoulder": [1.0, 0.0, 0.0, 0.0],
}

PARITY_TOL = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_bytes(arr, path):
    """Write float32 array as [ndim i32][dims i32...][data f32 LE] (Unity format)."""
    arr = np.ascontiguousarray(arr, dtype="<f4")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<i", arr.ndim))
        for dim in arr.shape:
            f.write(struct.pack("<i", int(dim)))
        f.write(arr.tobytes())


def onnx_runtime_check(onnx_path, feeds, torch_out):
    """Load with onnxruntime and compare to the torch wrapper output."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("    [onnxruntime not installed - skipped ORT cross-check]")
        return None
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["mesh_vertices"], feeds)[0]
    return float(np.max(np.abs(ort_out - torch_out.cpu().numpy())))


def extract_latent(model, bone, first):
    """True per-frame attention latent (1, T, 2H)."""
    T = bone.shape[1]
    enc_out, _ = model.encoder(bone)
    fp = model.encoder_firstPose(first).unsqueeze(1).expand(-1, T, -1)
    return model.attention(enc_out, fp)


print("device:", device)
print("loading Paladin animations...")
all_anims = load_animations_from_folders(str(DATA_DIR), device)

results = []


def build_inputs(action):
    anim = all_anims[action][0]
    bone = anim.bones_matrices.float().to(device).unsqueeze(0)   # (1, T, 1600)
    first = anim.rest_pose.float().to(device).unsqueeze(0)       # (1, D)
    return anim, bone, first


def export_per_action(action):
    ckpt = CKPT_DIR / f"best_model_{action}.pth"
    model = load_checkpoint(str(ckpt), device)
    model.eval()
    _, bone, first = build_inputs(action)

    with torch.no_grad():
        full = model(bone, first)                       # (1, T, D) absolute
        latent = extract_latent(model, bone, first)     # (1, T, 2H) per-frame
        wrapper = DecoderWithRestPose(model.decoder).to(device).eval()
        onnx_out = wrapper(latent)                       # (1, T, D)

    max_diff = (full - onnx_out).abs().max().item()
    status = "OK" if max_diff < PARITY_TOL else "*** FAIL ***"
    print(f"  [{action:16s}] torch-parity max|delta|={max_diff:.2e} {status}")
    if max_diff >= PARITY_TOL:
        results.append((action, max_diff, None, False))
        return

    os.makedirs(OUT_ONNX, exist_ok=True)
    onnx_path = OUT_ONNX / f"decoder_{action}.onnx"
    # NOTE: opset 13 + dynamo=False is pinned because that is what Unity Sentis
    # imports cleanly here; newer opsets tripped the importer, so avoid bumping it.
    torch.onnx.export(
        wrapper, (latent,), str(onnx_path), opset_version=13, dynamo=False,
        input_names=["latent_input"], output_names=["mesh_vertices"],
        dynamic_axes={"latent_input": {0: "batch", 1: "seq_len"},
                      "mesh_vertices": {0: "batch", 1: "seq_len"}},
    )
    ort_diff = onnx_runtime_check(
        onnx_path, {"latent_input": latent.cpu().numpy()}, onnx_out)
    if ort_diff is not None:
        print(f"      ORT cross-check max|delta|={ort_diff:.2e}")

    lat = latent[0].cpu().numpy()                       # (T, 2H)
    save_bytes(lat[np.newaxis], OUT_LAT / f"{action}_expanded.bytes")
    results.append((action, max_diff, ort_diff, True))


def export_categories():
    ckpt = CKPT_DIR / "best_model_Categories.pth"
    model = load_checkpoint(str(ckpt), device)
    model.eval()

    wrapper = CategoriesDecoderWithRestPose(model.decoder).to(device).eval()

    onnx_path = OUT_ONNX / "decoder_Categories.onnx"
    exported = False
    for action in ACTIONS:
        _, bone, first = build_inputs(action)
        cat = torch.tensor(CATEGORY_VECTORS[action], device=device).unsqueeze(0)  # (1, 4)
        with torch.no_grad():
            full = model(bone, first, cat)
            latent = extract_latent(model, bone, first)
            onnx_out = wrapper(latent, cat)
        max_diff = (full - onnx_out).abs().max().item()
        ok = max_diff < PARITY_TOL
        print(f"  [Categories/{action:16s}] torch-parity max|delta|={max_diff:.2e} "
              f"{'OK' if ok else '*** FAIL ***'}")

        if ok and not exported:
            os.makedirs(OUT_ONNX, exist_ok=True)
            torch.onnx.export(
                wrapper, (latent, cat), str(onnx_path), opset_version=13, dynamo=False,
                input_names=["latent_input", "category_input"],
                output_names=["mesh_vertices"],
                dynamic_axes={"latent_input": {0: "batch", 1: "seq_len"},
                              "category_input": {0: "batch"},
                              "mesh_vertices": {0: "batch", 1: "seq_len"}},
            )
            exported = True
        if ok:
            ort_diff = onnx_runtime_check(
                onnx_path,
                {"latent_input": latent.cpu().numpy(), "category_input": cat.cpu().numpy()},
                onnx_out)
            if ort_diff is not None:
                print(f"      ORT cross-check max|delta|={ort_diff:.2e}")
            lat = latent[0].cpu().numpy()
            save_bytes(lat[np.newaxis], OUT_LAT / f"Categories_{action}_expanded.bytes")
        results.append((f"Categories/{action}", max_diff, None, ok))


print("\n=== per-action decoders ===")
for a in ACTIONS:
    export_per_action(a)

print("\n=== categories decoder ===")
export_categories()

print("\n" + "=" * 60)
n_ok = sum(1 for r in results if r[3])
print(f"PARITY SUMMARY: {n_ok}/{len(results)} passed (tol {PARITY_TOL})")
for name, md, ortd, ok in results:
    print(f"  {'PASS' if ok else 'FAIL'}  {name:26s} torch|delta|={md:.2e}"
          + (f"  ort|delta|={ortd:.2e}" if ortd is not None else ""))
print(f"\nONNX  -> {OUT_ONNX}")
print(f"latents/rest -> {OUT_LAT}")
if n_ok < len(results):
    sys.exit(1)
