# lstm_attn_pca_model: deployed checkpoints and their origin

These are the deployed checkpoints for the lstm_attn_pca model. They are the exact
weights behind the Unity ONNX/latent files and the numbers reported in the thesis.

They were copied on 2026-07-06 from the cloud training run's results backup
(the `best_model_*.pth` files it produced), which is the same set the export
pipeline read. The files are byte-for-byte identical to that source (SHA256
checked on copy); they were not retrained or re-saved, and the checkpoint keys
are unchanged.

## SHA256 (checkpoints/)

The machine-readable manifest is [`checkpoints/SHA256SUMS`](checkpoints/SHA256SUMS)
in the standard `sha256sum` format. The same hashes are listed here for reading:

| File | SHA256 |
|------|--------|
| `best_model_Walk.pth` | `e63c8589a11206848b9487939aee8b3af13c3f1f2d5e65e9bbd09cdc1dec3c09` |
| `best_model_Jump.pth` | `de68fcbc2b9fc43e0b0d277380f5a2cc9a6026b638135224a138116683f282f1` |
| `best_model_Turn.pth` | `5cba74087e7759a90648408b0e7f52ebf42317dec6d2ffcafbdce39448c96607` |
| `best_model_LookOverShoulder.pth` | `c32ffd6452b0dae7f021de17c581e2c9e829f44f0b2efffb880e487e8131a9c7` |
| `best_model_Categories.pth` | `a04431bea3df5a50b1c53ad840569f5488bebf4a59b57994bf3e233bd25ef907` |

To re-check the files against the manifest:

```bash
python scripts/verify_checkpoint_provenance.py
```

## Layout

- `checkpoints/`: the 5 deployed `.pth` files listed above.
- `onnx/`: the 5 decoder ONNX graphs, byte-for-byte identical to the copies in
  `MotionViewer_Unity/Assets/Models/` that the runtime loads.
- `latents/`: the per-frame `*_expanded.bytes` latents, byte-for-byte identical
  to `MotionViewer_Unity/Assets/LatentVectors/`.

`onnx/` and `latents/` are rebuilt from `checkpoints/` by:

```bash
python export/export_unity.py    # checks ONNX vs PyTorch, max error below 1e-3
```

The committed `onnx/` files are the deployed graphs. Re-running the export
produces a graph that behaves the same (same outputs, same `latent_input`,
`category_input`, and `mesh_vertices` names), but the internal ONNX node names can
differ between runs, so the deployed bytes are the ones kept here.
