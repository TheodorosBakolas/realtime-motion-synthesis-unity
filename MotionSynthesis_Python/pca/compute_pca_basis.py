"""Offline PCA basis computation for the Decoder subspace.

Run this ONCE before training to compute the PCA basis for each animation's
vertex displacements.

Usage::

    python -m pca.compute_pca_basis                  # all actions + categories
    python -m pca.compute_pca_basis Walk             # single action
    python -m pca.compute_pca_basis --n_components 64
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from sklearn.decomposition import PCA


def _resample_linear(data, new_len):
    """Linearly resample (F, D) array to (new_len, D)."""
    F = data.shape[0]
    if new_len == F:
        return data.copy()
    from scipy.interpolate import interp1d
    old_t = np.linspace(0, 1, F)
    new_t = np.linspace(0, 1, new_len)
    interp = interp1d(old_t, data, axis=0, kind="linear")
    return interp(new_t).astype(np.float32)


def compute_pca_for_action(action_name, base_path, n_components, output_dir,
                           speed_factors=(0.8, 1.2)):
    """Compute the PCA basis from a single action's vertex displacements.

    Speed-resampled copies are folded in so that short clips still span a rich
    enough subspace. The 0.8-1.2x range is hand-picked - wide enough to add
    variety, narrow enough to avoid visibly distorting the motion.
    """
    folder = os.path.join(base_path, f"Paladin_{action_name}")
    mesh_file = os.path.join(folder, f"Paladin_{action_name}_deformed_vertices.npy")
    rest_file = os.path.join(folder, f"Paladin_{action_name}_rest_vertices.npy")

    if not os.path.exists(mesh_file):
        print(f"[SKIP] {mesh_file} not found")
        return None

    mesh = np.load(mesh_file).astype(np.float32)
    F, V, _ = mesh.shape
    mesh_flat = mesh.reshape(F, -1)

    if os.path.exists(rest_file):
        rest_flat = np.load(rest_file).astype(np.float32).reshape(-1)
    else:
        rest_flat = mesh_flat[0]

    deltas = mesh_flat - rest_flat[np.newaxis, :]

    all_deltas = [deltas]
    for factor in speed_factors:
        new_F = max(2, int(round(F * factor)))
        if new_F == F:
            continue
        aug_flat = _resample_linear(mesh_flat, new_F)
        aug_deltas = aug_flat - rest_flat[np.newaxis, :]
        all_deltas.append(aug_deltas)
    deltas_combined = np.concatenate(all_deltas, axis=0)
    F_total = deltas_combined.shape[0]

    print(f"\n{'='*60}")
    print(f"Action: {action_name}")
    print(f"  Original frames: {F}, Augmented total: {F_total}, "
          f"Vertices: {V}, Delta dims: {deltas.shape[1]}")

    K = min(n_components, F_total)
    if K < n_components:
        print(f"  NOTE: Reduced n_components from {n_components} to {K}")

    pca = PCA(n_components=K)
    pca.fit(deltas_combined)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    print(f"  PCA components: {K}")
    for check_k in [10, 20, 30, 50, K]:
        if check_k <= K:
            print(f"    K={check_k:3d}: {cumulative[check_k - 1] * 100:.4f}%")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"pca_{action_name}.npz")
    np.savez(
        output_path,
        V_pca=pca.components_.astype(np.float32),
        mean_delta=pca.mean_.astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
        explained_variance=pca.explained_variance_.astype(np.float32),
        rest_pose=rest_flat.astype(np.float32),
    )
    print(f"  Saved: {output_path}")
    return deltas


def compute_pca_categories(base_path, n_components, output_dir):
    """Compute a combined PCA basis from ALL action displacements."""
    actions = ["Walk", "Jump", "Turn", "LookOverShoulder"]
    all_deltas = []
    cat_rest_flat = None

    for action_name in actions:
        folder = os.path.join(base_path, f"Paladin_{action_name}")
        mesh_file = os.path.join(folder, f"Paladin_{action_name}_deformed_vertices.npy")
        rest_file = os.path.join(folder, f"Paladin_{action_name}_rest_vertices.npy")

        if not os.path.exists(mesh_file):
            print(f"[SKIP] {mesh_file} not found")
            continue

        mesh = np.load(mesh_file).astype(np.float32)
        mesh_flat = mesh.reshape(mesh.shape[0], -1)

        if os.path.exists(rest_file):
            rest = np.load(rest_file).astype(np.float32).reshape(-1)
        else:
            rest = mesh_flat[0]

        deltas = mesh_flat - rest[np.newaxis, :]
        all_deltas.append(deltas)
        if cat_rest_flat is None:
            cat_rest_flat = rest
        print(f"  Categories: loaded {action_name} - {deltas.shape[0]} frames")

    if not all_deltas:
        print("[ERROR] No mesh data found for Categories PCA")
        return

    combined = np.concatenate(all_deltas, axis=0)
    F_total = combined.shape[0]
    K = min(n_components, F_total)

    print(f"\n{'='*60}")
    print(f"Categories (combined)")
    print(f"  Total frames: {F_total}, Delta dims: {combined.shape[1]}")

    pca_obj = PCA(n_components=K)
    pca_obj.fit(combined)

    cumulative = np.cumsum(pca_obj.explained_variance_ratio_)
    print(f"  PCA components: {K}")
    for check_k in [10, 20, 30, 50, K]:
        if check_k <= K:
            print(f"    K={check_k:3d}: {cumulative[check_k - 1] * 100:.4f}%")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "pca_Categories.npz")
    np.savez(
        output_path,
        V_pca=pca_obj.components_.astype(np.float32),
        mean_delta=pca_obj.mean_.astype(np.float32),
        explained_variance_ratio=pca_obj.explained_variance_ratio_.astype(np.float32),
        explained_variance=pca_obj.explained_variance_.astype(np.float32),
        rest_pose=cat_rest_flat.astype(np.float32),
    )
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compute PCA basis for decoder subspace")
    parser.add_argument("action", nargs="?", default=None,
                        help="Specific action or omit for all")
    parser.add_argument("--n_components", type=int, default=64)
    parser.add_argument("--data_path", type=str, default="npy_files/Paladin")
    parser.add_argument("--output_dir", type=str, default="pca_basis")
    args = parser.parse_args()

    all_actions = ["Walk", "Jump", "Turn", "LookOverShoulder"]

    if args.action is None:
        for action in all_actions:
            compute_pca_for_action(action, args.data_path, args.n_components, args.output_dir)
        compute_pca_categories(args.data_path, args.n_components, args.output_dir)
    elif args.action == "Categories":
        compute_pca_categories(args.data_path, args.n_components, args.output_dir)
    else:
        compute_pca_for_action(args.action, args.data_path, args.n_components, args.output_dir)

    print(f"\nDone. PCA basis files are in: {args.output_dir}/")


if __name__ == "__main__":
    main()
