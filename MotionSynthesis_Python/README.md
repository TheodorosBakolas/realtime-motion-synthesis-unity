# Motion Synthesis (Python)

Training, evaluation, PCA-basis computation, and ONNX/latent export for the
lstm_attn_pca motion-synthesis model. The model turns a bone animation into a
moving mesh, and the exported decoders and per-frame latents run in the Unity app.

## Setup

The recommended way is the conda environment, which pins a CUDA-enabled PyTorch:

```bash
conda env create -f environment.yaml
conda activate motion
```

You can also install into an existing Python 3.11 environment:

```bash
pip install -r requirements.txt
```

## Layout

| Path | Role |
|------|------|
| `main.py` | CLI: train, evaluate, compute-pca, synthesis. |
| `models/` | The model: encoders, frame-level attention, PCA and FiLM decoder. |
| `training/` | Training loops, geometry losses, metrics, augmentation. |
| `data/` | Dataset classes and animation/geometry loading. |
| `pca/` | PCA-basis computation for the decoder subspace. |
| `export/export_unity.py` | Export decoders to ONNX and per-frame latent `.bytes` for Unity. |
| `config/` | `default.yaml` (base) and `lstm_attn_pca.yaml` (deployed schedule). |
| `lstm_attn_pca_model/` | Deployed checkpoints (`checkpoints/`), their `onnx/` and `latents/`, and `CHECKPOINTS.md`. |
| `npy_files/Paladin/` | Ground-truth animation data (4 actions). |
| `pca_basis/` | Stored PCA bases used by the decoder. |
| `tests/` | Tests for every part, on a tiny made-up character, and for the deployed models. |
| `scripts/` | `verify_onnx.py` and `verify_checkpoint_provenance.py`. |
| `compute_pca_adequacy.py` | PCA-reconstruction adequacy (writes to `../evidence/`). |
| `blender scripts/` | Offline Blender tools that generated the training data (see below). |

## Data generation (Blender)

The `blender scripts/` folder holds the offline tools used to produce the
ground-truth data in `npy_files/Paladin/`. They require Blender (they import
`bpy`) and are not part of the training or runtime path; they are included to
document how the dataset was made.

| Script | Role |
|--------|------|
| `FBX_to_numpy_Addon.py` | Blender add-on that exports an FBX animation to the per-action `.npy` files (bone transforms, deformed vertices, faces, rest vertices). |
| `LBS.py` | Linear blend skinning helper used while preparing the mesh/skeleton data. |

## Checkpoints

`lstm_attn_pca_model/checkpoints/` holds the deployed weights and is treated as read-only:
`evaluate`, `export`, and `synthesis` load from it. Training writes new
checkpoints to `trained_models/`, so it never overwrites the deployed ones. You
can check the deployed files against their recorded hashes at any time:

```bash
python scripts/verify_checkpoint_provenance.py
```

## Usage

```bash
# Evaluate a deployed model (one action, or all if omitted)
python main.py evaluate Walk
python main.py evaluate

# Cross-action blending (synthesis) with the deployed models
python main.py synthesis

# Compute the PCA basis (writes to pca_basis/)
python main.py compute-pca

# Retrain on the deployed schedule (writes to trained_models/)
python main.py train Walk --version lstm_attn_pca
python main.py train Categories --version lstm_attn_pca
```

## Export to Unity

This rebuilds the ONNX decoders and per-frame latents in `lstm_attn_pca_model/` from the
checkpoints, and checks each one against the full PyTorch model (max vertex error
below 1e-3) before writing it:

```bash
python export/export_unity.py
```

The committed `lstm_attn_pca_model/onnx/` and `lstm_attn_pca_model/latents/` are the deployed files,
byte-for-byte identical to the copies baked into `MotionViewer_Unity/Assets/`.
Re-exporting reproduces them with the same outputs and the same input/output
names.

## Verify

```bash
python scripts/verify_onnx.py          # exported ONNX vs PyTorch
python -m unittest                     # all tests, about 20 seconds
python compute_pca_adequacy.py         # PCA adequacy, writes ../evidence/
```
