"""Export the decoders to ONNX and the encoded clips to .bytes files, for Unity.

An exported decoder must match the full PyTorch model to < 1e-3 max abs vertex error,
or the file is not written.

  * The model uses frame-level attention, so the latent is genuinely per-frame. The
    "expanded" .bytes hold that true per-frame attention output.
  * The PCA reconstruction and the delta + rest-pose step are part of the ONNX file,
    matching models/motion_model.py::forward.

Outputs go to lstm_attn_pca_model/onnx/ and lstm_attn_pca_model/latents/ (beside the
checkpoints). The Unity project has a copy of them in MotionViewer_Unity/Assets/.

Run:  python export/export_unity.py
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent  # MotionSynthesis_Python/
sys.path.insert(0, str(ROOT))

from data.actions import ACTIONS, CATEGORY_VECTORS  # noqa: E402
from data.loading import load_animations_from_folders  # noqa: E402
from export.onnx_wrappers import DecoderWithRestPose  # noqa: E402
from models import load_checkpoint  # noqa: E402

PARITY_TOL = 1e-3


def save_bytes(array, path):
    """Write float32 array as [ndim i32][dims i32...][data f32 LE] (Unity format)."""
    array = np.ascontiguousarray(array, dtype="<f4")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"<{1 + array.ndim}i", array.ndim, *array.shape) + array.tobytes())


def write_onnx(decoder, inputs, path):
    """Save the decoder as an ONNX file. ``inputs`` is a dict with one example of each input."""
    axes = {
        "latent_input": {0: "batch", 1: "seq_len"},
        "category_input": {0: "batch"},
        "mesh_vertices": {0: "batch", 1: "seq_len"},
    }
    names = [*inputs, "mesh_vertices"]
    path.parent.mkdir(parents=True, exist_ok=True)
    # opset 13 + dynamo=False is pinned because that is what Unity Sentis imports
    # cleanly here; newer opsets tripped the importer, so avoid bumping it.
    torch.onnx.export(
        decoder, tuple(inputs.values()), str(path), opset_version=13, dynamo=False,
        input_names=names[:-1], output_names=names[-1:],
        dynamic_axes={name: axes[name] for name in names},
    )


def run_onnx(path, inputs):
    """What the exported file gives for the same inputs, or None without onnxruntime."""
    try:
        import onnxruntime
    except ImportError:
        print("    [onnxruntime not installed - skipped ORT cross-check]")
        return None
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {name: value.cpu().numpy() for name, value in inputs.items()}
    return torch.from_numpy(session.run(["mesh_vertices"], feeds)[0])


def export_model(name, clips, model_dir, device):
    """Export one model and its clips. Returns whether each clip matches the full model."""
    model = load_checkpoint(str(model_dir / "checkpoints" / f"best_model_{name}.pth"), device).eval()
    decoder = DecoderWithRestPose(model.decoder).eval()
    onnx_path = model_dir / "onnx" / f"decoder_{name}.onnx"
    results = []
    for clip in clips:
        bones, first_pose = clip.model_input(device)
        clip_name, category = clip.action_name, None
        if name == "Categories":
            clip_name = f"Categories_{clip.action_name}"
            category = torch.tensor([CATEGORY_VECTORS[clip.action_name]], device=device)

        with torch.no_grad():
            inputs = {"latent_input": model.encode(bones, first_pose)}
            if category is not None:
                inputs["category_input"] = category
            vertices = decoder(*inputs.values())
            difference = (model(bones, first_pose, category) - vertices).abs().max().item()
        matches = difference < PARITY_TOL
        print(f"  [{clip_name:27s}] torch-parity max|delta|={difference:.2e} "
              f"{'OK' if matches else '*** FAIL ***'}")
        if matches:
            if not any(results):  # one file does for every clip
                write_onnx(decoder, inputs, onnx_path)
            exported = run_onnx(onnx_path, inputs)
            if exported is not None:
                difference = (exported - vertices.cpu()).abs().max().item()
                print(f"      ORT cross-check max|delta|={difference:.2e}")
            save_bytes(inputs["latent_input"].cpu().numpy(),
                       model_dir / "latents" / f"{clip_name}_expanded.bytes")
        results.append(matches)
    return results


def main(model_dir=ROOT / "lstm_attn_pca_model", data_dir=ROOT / "npy_files" / "Paladin"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    animations = load_animations_from_folders(str(data_dir), device)
    clips = [animations[action][0] for action in ACTIONS]

    results = []
    for clip in clips:
        results += export_model(clip.action_name, [clip], model_dir, device)
    results += export_model("Categories", clips, model_dir, device)

    print(f"\n{sum(results)}/{len(results)} match the full model (tol {PARITY_TOL})")
    print(f"Files are in {model_dir / 'onnx'} and {model_dir / 'latents'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
