# Deployment / Run Instructions

These are the steps to reproduce and run the deployed model. Run the commands
from `MotionSynthesis_Python/` unless noted otherwise.

## 1. Python environment

```bash
conda env create -f environment.yaml
conda activate motion
```

You can instead run `pip install -r requirements.txt` in a Python 3.11
environment.

## 2. Retrain (optional)

The deployed checkpoints already ship in `lstm_attn_pca_model/checkpoints/`, so this step is
optional. Training writes to `trained_models/` and never overwrites them.

```bash
python main.py compute-pca                          # only if pca_basis/ is missing
python main.py train Walk --version lstm_attn_pca
python main.py train Categories --version lstm_attn_pca
```

## 3. Export decoders and latents for Unity

```bash
python export/export_unity.py
```

This writes `lstm_attn_pca_model/onnx/*.onnx` and `lstm_attn_pca_model/latents/*.bytes`, checking each
against the PyTorch model (max vertex error below 1e-3) first. These match the
copies already baked into `MotionViewer_Unity/Assets/Models/` and
`MotionViewer_Unity/Assets/LatentVectors/`, so you only need to copy them over if you
retrained and want to update the app.

## 4. Run the real-time app

1. Open `MotionViewer_Unity/` in Unity 6000.3.10f1.
2. Open and play `Assets/Scenes/MainScene.unity`.
3. The characters synthesise in real time. Use the on-screen UI to switch and
   blend actions.

## 5. Benchmark (optional)

With the scene playing, `RuntimeBenchmark` writes logs to a `runtime_logs/` folder
next to the build (or project), NOT to `evidence/`:

- Press B for synthesis latency per decoder (a warmup run, then timed runs).
- Press F for playback FPS.

A fresh run does not update the committed evidence. To refresh the measured
numbers, manually copy the new logs from that `runtime_logs/` folder into
`evidence/runtime_logs/` before committing.

## 6. Regenerate evidence (optional)

```bash
python compute_pca_adequacy.py        # writes ../evidence/pca_adequacy.csv
python scripts/verify_onnx.py         # exported ONNX vs PyTorch
python scripts/verify_checkpoint_provenance.py
```
