"""Verify the exported ONNX decoders reproduce the PyTorch model.

For each decoder, the real per-frame latent is run through both the full PyTorch model
and the exported ONNX (via onnxruntime); the script reports the max vertex error.

The export graph itself is exact: export_unity.py's torch-parity gate is 0.00.
onnxruntime's LSTM kernel differs slightly from PyTorch's (a few e-5 CPU-vs-CPU here; up
to a few e-3 when the model runs on GPU), so the tolerance below leaves comfortable headroom.

    python scripts/verify_onnx.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.actions import ACTIONS, CATEGORY_VECTORS  # noqa: E402
from data.loading import load_animations_from_folders  # noqa: E402
from export.export_unity import run_onnx  # noqa: E402
from models import load_checkpoint  # noqa: E402

TOL = 1e-2  # loose enough for onnxruntime's LSTM drift, tight enough to catch a real regression


def difference(model, onnx_path, clip, category=None):
    """Largest distance between the PyTorch model and its ONNX file, over one clip."""
    bones, first_pose = clip.model_input("cpu")
    with torch.no_grad():
        inputs = {"latent_input": model.encode(bones, first_pose)}
        if category is not None:
            inputs["category_input"] = category
        expected = model(bones, first_pose, category)
    exported = run_onnx(onnx_path, inputs)
    if exported is None:
        sys.exit("ERROR: onnxruntime is not installed. Run:  pip install onnxruntime")
    return (exported - expected).abs().max().item()


def main(model_dir=ROOT / "lstm_attn_pca_model", data_dir=ROOT / "npy_files" / "Paladin"):
    animations = load_animations_from_folders(str(data_dir), torch.device("cpu"))
    checks = [(action, action, None) for action in ACTIONS]
    checks += [("Categories", action, torch.tensor([CATEGORY_VECTORS[action]])) for action in ACTIONS]

    failed = 0
    for name, action, category in checks:
        model = load_checkpoint(str(model_dir / "checkpoints" / f"best_model_{name}.pth")).eval()
        worst = difference(model, model_dir / "onnx" / f"decoder_{name}.onnx",
                           animations[action][0], category)
        passed = worst < TOL  # also False if the result is not a number
        failed += not passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name:10s} {action:16s} max|delta|={worst:.2e}")
    print(f"\n{len(checks) - failed}/{len(checks)} passed (tol {TOL})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
