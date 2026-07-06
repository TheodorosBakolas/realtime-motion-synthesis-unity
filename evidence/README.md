# evidence/

Measurement files cited by the thesis evaluation (Chapter 5).

`runtime_logs/` holds the Unity runtime measurements written by
`RuntimeBenchmark.cs`. Press B during play for synthesis latency per decoder, and
F for playback FPS. The `RuntimeLatency_build_*.txt` files hold the per-decoder
latency (a warmup run plus timed runs), and the `RuntimeFPS_build_*.txt` files
hold the playback FPS for the 3-character crowd.

The FPS log records frame timing only, not the character count, so the procedure
matters: start the scene with the 3-character crowd running (all three
synthesising and playing), then press F to record. The committed FPS log was
captured that way.

`pca_adequacy.csv` reports how well the stored PCA basis (K = 64) reconstructs the
real clip deltas, per action. It is produced by
`MotionSynthesis_Python/compute_pca_adequacy.py`.

To regenerate: run the Unity benchmark (it writes into `runtime_logs/`), or run
`python compute_pca_adequacy.py` from `MotionSynthesis_Python/` (it rewrites
`pca_adequacy.csv`).

This branch reproduces the deployed model. The earlier architecture comparison
lives on the `refactor` branch and in the git history.
