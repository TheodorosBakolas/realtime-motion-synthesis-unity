# Real-Time Neural Motion Synthesis

A neural network that animates 3D characters live in Unity and blends their movements, for example from a walk into a jump.

This is my master's thesis at the [Department of Computer Science and Engineering](https://www.cse.uoi.gr/?lang=en), University of Ioannina (2026), supervised by Professor Ioannis Fudos and graded 10/10.

<img alt="Three armoured characters walking, jumping and turning in the Unity app, next to the sliders that mix their movements" src="images/demo.webp" width="100%">

## What it does

- **Animates with a neural network:** the network predicts how the whole surface of the character moves, all 7,825 points of it. Games normally calculate this from the character's bones.
- **Blends movements live:** you mix walking, jumping, turning and looking over the shoulder with sliders.
- **Runs up to three characters at once**, each with its own mix.

## Results

| What | Result |
|---|---|
| Time to create a movement | 3 to 17 ms |
| Playback with three characters | Far above 60 frames per second |
| Average error of the model that blends all four movements | 1.38% of the motion |
| Size of the network | About 3.4 million parameters |

Speed was measured on an NVIDIA RTX 3060 Ti. The network was trained and tested on one character with four movements, so the error shows how well it reproduces those movements, not new ones. The raw measurements are in [evidence/](evidence/).

## How it works

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/pipeline-dark.webp">
  <img alt="The four training steps in Python, and the four steps that run live in Unity" src="images/pipeline-light.webp" width="100%">
</picture>
</p>

1. **Training (Python, PyTorch):** the network learns to turn the movement of the bones into the movement of the surface.
2. **Export (ONNX):** only the small part that draws the movement is exported, together with a compact description of each frame.
3. **Live app (Unity, C#):** Unity runs that part on the graphics card. To blend two movements, it mixes their descriptions and draws the result.

<details>
<summary>Technical details of the model</summary>

The model is called `lstm_attn_pca` after its main parts:

- A bone encoder and a first-pose encoder feed frame-level cross-attention.
- A decoder predicts the change from a rest pose in a PCA subspace with 64 directions.
- FiLM conditioning lets one model cover all four movements (the "Categories" model).
- Movements are blended with spherical linear interpolation (SLERP) of their latent vectors.

</details>

## Run it

Open `MotionViewer_Unity/` in Unity 6000.3.10f1 and play `Assets/Scenes/MainScene.unity`. The trained model is included.

To train or export the model yourself, see the [Python README](MotionSynthesis_Python/README.md) and the [full instructions](MotionSynthesis_Python/DEPLOY_INSTRUCTIONS.md).

## What's in this repository

| Folder | What it is |
|---|---|
| [MotionViewer_Unity/](MotionViewer_Unity/) | The Unity app |
| [MotionSynthesis_Python/](MotionSynthesis_Python/) | Training, evaluation and export |
| [MotionSynthesis_Python/lstm_attn_pca_model/](MotionSynthesis_Python/lstm_attn_pca_model/) | The trained models, with their [origin and checksums](MotionSynthesis_Python/lstm_attn_pca_model/CHECKPOINTS.md) |
| [evidence/](evidence/) | The measurements behind the results |

This repository has the final model only. The thesis also compares it with earlier designs, which aren't included here.

### Where to start reading

| File | What it does |
|---|---|
| [motion_model.py](MotionSynthesis_Python/models/motion_model.py) | The network: it connects the encoders, the attention and the decoder |
| [decoder.py](MotionSynthesis_Python/models/decoder.py) | Predicts the movement of all 7,825 points from a short list of numbers |
| [trainer.py](MotionSynthesis_Python/training/trainer.py) | Trains the network in two phases and keeps the best version |
| [export_unity.py](MotionSynthesis_Python/export/export_unity.py) | Exports the network for Unity, and saves the file only if it matches the original |
| [DecoderInference.cs](MotionViewer_Unity/Assets/Scripts/DecoderInference.cs) | Runs the network inside Unity |
| [MotionBlender.cs](MotionViewer_Unity/Assets/Scripts/MotionBlender.cs) | Mixes movements of different lengths without stretching them |

## Credits

The Paladin character and its animations are from [Adobe Mixamo](https://www.mixamo.com).
