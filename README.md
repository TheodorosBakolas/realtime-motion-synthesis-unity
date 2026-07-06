# Real-Time Neural Motion Synthesis

This project deforms a rigged character mesh in real time with a neural network,
and blends between motions. For each action, a PyTorch model learns to turn a
bone animation into the moving mesh. The trained decoders are exported to ONNX
together with per-frame latent vectors, and a Unity app runs them live: it shows
a small crowd (up to three characters, set in MultiCharacterController) and blends
one motion into another (for example walk into jump) by interpolating the latents.

The model is called lstm_attn_pca after its main parts. It uses a bone encoder
and a first-pose encoder that feed frame-level cross-attention, a PCA-subspace
decoder (K = 64) that predicts a mesh delta from the rest pose, and FiLM
conditioning for the multi-action "Categories" model.

## Repository layout

| Path | What it is |
|------|------------|
| [MotionSynthesis_Python/](MotionSynthesis_Python/) | Python: training, evaluation, PCA, and ONNX/latent export. See its [README](MotionSynthesis_Python/README.md). |
| `MotionSynthesis_Python/lstm_attn_pca_model/` | The deployed checkpoints with their ONNX/latent exports, plus `CHECKPOINTS.md` recording their origin and hashes. |
| [MotionViewer_Unity/](MotionViewer_Unity/) | The Unity app that runs the decoders in real time (Unity 6000.3.10f1, Inference Engine / Sentis). |
| [evidence/](evidence/) | Measurement files cited by the thesis (runtime logs, PCA-adequacy CSV). |

## Quick start

To train, evaluate, or export the model, see
[MotionSynthesis_Python/README.md](MotionSynthesis_Python/README.md).

To run the real-time app, open `MotionViewer_Unity/` in Unity 6000.3.10f1 and play
`Assets/Scenes/MainScene.unity`. The full steps are in
[MotionSynthesis_Python/DEPLOY_INSTRUCTIONS.md](MotionSynthesis_Python/DEPLOY_INSTRUCTIONS.md).

## Scope

This branch contains the deployed model only. The earlier architecture
comparison (the exploratory variants and their evaluation) is not reproduced
here; it stays on the `refactor` branch and in the project history.
