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

import numpy as np
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA

from data.actions import ACTIONS


def _resample_linear(data, new_len):
    """Linearly resample (F, D) array to (new_len, D)."""
    F = data.shape[0]
    if new_len == F:
        return data.copy()
    old_t = np.linspace(0, 1, F)
    new_t = np.linspace(0, 1, new_len)
    interp = interp1d(old_t, data, axis=0, kind="linear")
    return interp(new_t).astype(np.float32)


def _load_clip(action_name, base_path):
    """Vertices of every frame (F, V*3) and of the rest pose (V*3), or None without data."""
    clip_name = f"Paladin_{action_name}"
    prefix = os.path.join(base_path, clip_name, clip_name)
    mesh_file = f"{prefix}_deformed_vertices.npy"
    if not os.path.exists(mesh_file):
        print(f"[SKIP] {mesh_file} not found")
        return None

    mesh = np.load(mesh_file).astype(np.float32)
    mesh = mesh.reshape(len(mesh), -1)
    rest_file = f"{prefix}_rest_vertices.npy"
    rest = np.load(rest_file).astype(np.float32).reshape(-1) if os.path.exists(rest_file) else mesh[0]
    return mesh, rest


def _fit_and_save(name, deltas, rest, n_components, output_dir):
    """Find the main directions of the movements in ``deltas`` and save them for the decoder."""
    n_components = min(n_components, len(deltas))
    pca = PCA(n_components=n_components).fit(deltas)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    print(f"\n{'='*60}\n{name}: {len(deltas)} frames, {deltas.shape[1]} numbers per frame")
    print(f"  PCA components: {n_components}")
    for k in sorted({10, 20, 30, 50, n_components}):
        if k <= n_components:
            print(f"    K={k:3d}: {cumulative[k - 1] * 100:.4f}%")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"pca_{name}.npz")
    np.savez(
        output_path,
        V_pca=pca.components_.astype(np.float32),
        mean_delta=pca.mean_.astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
        explained_variance=pca.explained_variance_.astype(np.float32),
        rest_pose=rest.astype(np.float32),
    )
    print(f"  Saved: {output_path}")


def compute_pca_for_action(action_name, base_path, n_components, output_dir,
                           speed_factors=(0.8, 1.2)):
    """Compute the PCA basis from a single action's vertex displacements.

    Speed-resampled copies are folded in so that short clips still span a rich
    enough subspace. The 0.8-1.2x range is hand-picked - wide enough to add
    variety, narrow enough to avoid visibly distorting the motion.
    """
    clip = _load_clip(action_name, base_path)
    if clip is None:
        return
    mesh, rest = clip
    lengths = [max(2, round(len(mesh) * factor)) for factor in speed_factors]
    variants = [_resample_linear(mesh, length) for length in lengths if length != len(mesh)]
    _fit_and_save(action_name, np.concatenate([mesh, *variants]) - rest, rest, n_components, output_dir)


def compute_pca_categories(base_path, n_components, output_dir):
    """Compute a combined PCA basis from ALL action displacements."""
    clips = [clip for clip in (_load_clip(action, base_path) for action in ACTIONS) if clip]
    if not clips:
        print("[ERROR] No mesh data found for Categories PCA")
        return
    deltas = np.concatenate([mesh - rest for mesh, rest in clips])
    _fit_and_save("Categories", deltas, clips[0][1], n_components, output_dir)


def compute_bases(action=None, n_components=64, data_path="npy_files/Paladin", output_dir="pca_basis"):
    """Compute the basis of one action or of "Categories", or all of them."""
    for name in [action] if action else [*ACTIONS, "Categories"]:
        if name == "Categories":
            compute_pca_categories(data_path, n_components, output_dir)
        else:
            compute_pca_for_action(name, data_path, n_components, output_dir)
    print(f"\nDone. PCA basis files are in: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Compute PCA basis for decoder subspace")
    parser.add_argument("action", nargs="?", default=None,
                        help="Walk / Jump / Turn / LookOverShoulder / Categories, or omit for all")
    parser.add_argument("--n_components", type=int, default=64)
    parser.add_argument("--data_path", type=str, default="npy_files/Paladin")
    parser.add_argument("--output_dir", type=str, default="pca_basis")
    args = parser.parse_args()
    compute_bases(args.action, args.n_components, args.data_path, args.output_dir)


if __name__ == "__main__":
    main()
