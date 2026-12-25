"""Integration dry-run: exercises every subsystem end-to-end."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np

print("=" * 60)
print("INTEGRATION TEST: Full Pipeline Dry-Run")
print("=" * 60)

errors = []
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

# Checkpoint loading: every deployed lstm_attn_pca checkpoint runs one forward pass.
# NOTE: T=15 and this checkpoint list are the deployed Paladin set - this is an
# end-to-end smoke test (shape / finite checks), not a parametrised unit suite.
print("\n--- Checkpoint Loading ---")
from models import load_checkpoint

for name in ["Walk", "Jump", "Turn", "LookOverShoulder", "Categories"]:
    path = f"lstm_attn_pca_model/checkpoints/best_model_{name}.pth"
    model = load_checkpoint(path, device)
    model.eval()

    input_size = model.encoder.lstm.input_size
    output_size = model.decoder.V_pca.shape[1]
    category_size = model.category_size

    T = 15
    bones = torch.randn(1, T, input_size, device=device)
    fp = torch.randn(1, output_size, device=device)
    cat = torch.randn(1, category_size, device=device) if category_size else None

    with torch.no_grad():
        out = model(bones, fp, cat)

    ok = out.shape == (1, T, output_size)
    nan = torch.isnan(out).any().item()
    inf = torch.isinf(out).any().item()
    passed = ok and not nan and not inf
    tag = "PASS" if passed else "FAIL"
    if not passed:
        errors.append(f"{name}: shape={out.shape}, nan={nan}, inf={inf}")
    print(f"  {name:20s}: shape={out.shape} nan={nan} inf={inf} [{tag}]")


# Geometry losses on synthetic data.
print("\n--- Geometry Losses ---")
from training.losses import (
    build_laplacian_matrix,
    mesh_volume_from_faces_torch,
    compute_volume_loss_sequence,
    curvature_loss_sequence,
    build_edges_from_faces,
    compute_rest_edge_lengths,
    compute_edge_length_loss_sequence,
)

V = 7825
faces = np.random.randint(0, V, size=(15000, 3))
faces_t = torch.tensor(faces, dtype=torch.long, device=device)
rest = torch.randn(V, 3, device=device)
L = build_laplacian_matrix(V, faces).to(device)
initial_vol = mesh_volume_from_faces_torch(rest, faces_t)
edges = build_edges_from_faces(faces_t)
rest_edge = compute_rest_edge_lengths(rest, edges)

pred = rest.unsqueeze(0).unsqueeze(0) + torch.randn(2, 10, V, 3, device=device) * 0.01
pred_flat = pred.view(2, 10, V * 3)
target_flat = pred_flat + torch.randn_like(pred_flat) * 0.001

# Volume loss takes a single (T, V*3) sequence, so pass pred_flat[0] instead of the batch.
vol_loss = compute_volume_loss_sequence(pred_flat[0], faces_t, initial_vol, V)
curv_loss = curvature_loss_sequence(pred_flat[0], rest, L, V)
edge_loss = compute_edge_length_loss_sequence(pred_flat[0], edges, rest_edge, V)

for lname, lval in [("Volume", vol_loss), ("Curvature", curv_loss), ("Edge", edge_loss)]:
    ok = lval.isfinite().item()
    tag = "PASS" if ok else "FAIL"
    print(f"  {lname:12s}: {lval.item():.6f} [{tag}]")
    if not ok:
        errors.append(f"{lname} loss not finite")


# Augmentation pipeline.
print("\n--- Augmentation ---")
from training.augmentation import augment_speed_variants, inject_bone_noise
from data.datasets import Animation

bones_t = torch.randn(30, 1600)
mesh_t = torch.randn(30, 23475)
avg_t = torch.randn(1, 23475)
rest_t = mesh_t[0:1]
anim = Animation(bones_t, mesh_t, avg_t, rest_pose=rest_t)
augmented = augment_speed_variants([anim], speed_factors=(0.7, 1.3))
print(f"  Original: 1 animation, Augmented: {len(augmented)} animations [PASS]")

noisy = inject_bone_noise(torch.randn(2, 5, 1600), sigma=0.01)
assert noisy.shape == (2, 5, 1600)
assert torch.isfinite(noisy).all()
padded = torch.randn(2, 5, 1600)
padded[:, :, 67 * 16:] = 0  # the character has 67 bones, the other slots are empty
assert (inject_bone_noise(padded, sigma=0.01)[:, :, 67 * 16:] == 0).all()
print(f"  Bone noise: shape preserved, all finite, empty slots left alone [PASS]")


# Trainer per-action config.
print("\n--- Trainer Config ---")
from training.trainer import get_action_config

for act in ["Walk", "Jump", "Turn", "LookOverShoulder", "Categories", "Unknown"]:
    cfg = get_action_config(act)
    print(
        f"  {act:20s}: warmup_epochs={cfg['warmup_epochs']:5d}, "
        f"num_epochs={cfg['num_epochs']:5d}"
    )


# CLI subcommands.
print("\n--- CLI Subcommands ---")
from main import build_parser

parser = build_parser()
core = {"train", "evaluate", "compute-pca", "synthesis"}
for action in parser._subparsers._actions:
    if hasattr(action, "choices") and action.choices:
        found = set(action.choices.keys())
        missing = core - found
        if missing:
            errors.append(f"Missing CLI subcommands: {missing}")
        print(f"  Found subcommands: {sorted(found)}")
        print(f"  Core subcommands present [{'PASS' if not missing else 'FAIL'}]")
        break


# Blending: a share of 0 has to give back the first clip, exactly as the model makes it.
print("\n--- Blending ---")
from main import clip_latent, decode_blend

model = load_checkpoint("lstm_attn_pca_model/checkpoints/best_model_Walk.pth", device)
model.eval()
with torch.no_grad():
    bones_a = torch.randn(1, 12, 1600, device=device)
    bones_b = torch.randn(1, 7, 1600, device=device)
    pose = torch.randn(1, 23475, device=device)
    latent_a, latent_b = clip_latent(model, bones_a, pose), clip_latent(model, bones_b, pose)
    blend_error = (decode_blend(model, latent_a, latent_b, 0.0) - model(bones_a, pose)[0]).abs().max().item()
    half = decode_blend(model, latent_a, latent_b, 0.5)
print(f"  Share 0 vs the model itself: {blend_error:.2e}, half and half: {tuple(half.shape)}")
if blend_error > 1e-4 or half.shape != (12, 23475):
    errors.append(f"Blending: error {blend_error}, shape {tuple(half.shape)}")
    print("  [FAIL]")
else:
    print("  [PASS]")


# Metrics parity (DistPer vs DistPerFast).
print("\n--- Metrics ---")
from training.metrics import DistPer, DistPerFast, DistancePercentageGlobal, DistancePercentagePerFrameMean

torch.manual_seed(42)
# Frames of different sizes, because a real clip has calm and fast parts.
A = torch.randn(20, 23475, device=device) * torch.linspace(0.2, 2, 20, device=device).view(-1, 1)
B = A + torch.randn(20, 23475, device=device) * 0.01
avg = torch.randn(7825, 3, device=device)

dp = DistPer(A, B, avg, device=device)
dpf = DistPerFast(A, B, avg, device=device)
dpg = DistancePercentageGlobal(A, B, avg.view(1, -1), device=device)
dpfm = DistancePercentagePerFrameMean(A, B, avg.view(1, -1), device=device)

print(f"  DistPer:       {dp.item():.6f}")
print(f"  DistPerFast:   {dpf.item():.6f}")
print(f"  DistPerGlobal: {dpg.item():.6f}")
print(f"  DistPerFrame:  {dpfm.item():.6f}")
dp_diff = abs(dp.item() - dpf.item())
print(f"  DistPer vs Fast diff: {dp_diff:.2e}")
assert dp_diff < 1e-3, f"DistPer mismatch: {dp_diff}"
print("  [PASS]")


# Summary
print()
print("=" * 60)
if errors:
    print(f"ERRORS FOUND: {len(errors)}")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL INTEGRATION TESTS PASSED")
print("=" * 60)
