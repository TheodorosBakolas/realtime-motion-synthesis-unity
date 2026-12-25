"""Compute PCA adequacy: the TRUE K=64 reconstruction error of each action's real
clip deltas, projected onto the stored orthonormal basis in pca_basis/pca_*.npz.

Why this exists (thesis Chapter 3/5 evidence):
  The `explained_variance_ratio` stored in the .npz is normalised within the
  retained K components and therefore cannot justify K on its own. This script
  reports the honest, unambiguous quantity instead: how well the fixed K=64 basis
  reconstructs the ACTUAL animation frames (no augmentation), measured as
  variance captured, relative RMS error, absolute RMSE, and worst per-vertex L2.

Convention matches compute_pca_basis.py exactly:
  delta = deformed_vertices - rest_vertices ; the stored V_pca rows are the
  orthonormal sklearn PCA components, mean_delta = PCA mean. Projection is thus
  coeffs = (delta - mean_delta) @ V_pca.T ; recon = coeffs @ V_pca.

Output:
  evidence/pca_adequacy.csv  (repo-root evidence/, cited by the thesis)
  prints a Markdown table for direct inclusion.

Run: conda run -n motion --no-capture-output python compute_pca_adequacy.py
"""
import os
from pathlib import Path

import numpy as np

from data.actions import ACTIONS

# paths are hardcoded to the Paladin dataset because this is a
# thesis-evidence script, not a general tool; K is read from the stored basis
# (see adequacy() below) instead of being re-chosen here, so the number stays honest.
DATA = "npy_files/Paladin"
PCA = "pca_basis"
OUT_CSV = str(Path(__file__).resolve().parent.parent / "evidence" / "pca_adequacy.csv")


def load_clip_deltas(action):
    """Original (non-augmented) clip deltas, matching compute_pca_basis convention."""
    folder = os.path.join(DATA, f"Paladin_{action}")
    mesh = np.load(os.path.join(folder, f"Paladin_{action}_deformed_vertices.npy")).astype(np.float64)
    F = mesh.shape[0]
    mesh_flat = mesh.reshape(F, -1)  # (F, 23475)
    rest_file = os.path.join(folder, f"Paladin_{action}_rest_vertices.npy")
    if os.path.exists(rest_file):
        rest = np.load(rest_file).astype(np.float64).reshape(-1)
    else:
        rest = mesh_flat[0]
    return mesh_flat - rest[None, :], F  # (F, 23475)


def adequacy(deltas, npz):
    V = npz["V_pca"].astype(np.float64)          # (K, D) orthonormal rows
    mean = npz["mean_delta"].astype(np.float64)  # (D,)
    K, D = V.shape
    # orthonormality check (should be ~identity)
    ortho_err = float(np.abs(V @ V.T - np.eye(K)).max())
    centered = deltas - mean[None, :]            # (F, D)
    coeffs = centered @ V.T                       # (F, K)
    recon = coeffs @ V                            # (F, D)
    residual = centered - recon
    ss_tot = float((centered ** 2).sum())
    ss_res = float((residual ** 2).sum())
    var_capt = 100.0 * (1.0 - ss_res / ss_tot)   # % variance captured by K=64
    rel_rms = 100.0 * np.sqrt(ss_res / ss_tot)   # % relative RMS error
    rmse = float(np.sqrt((residual ** 2).mean())) # mesh units, per coordinate
    # worst per-frame per-vertex L2 displacement error (mesh units)
    res_v = residual.reshape(residual.shape[0], -1, 3)
    max_vertex_l2 = float(np.sqrt((res_v ** 2).sum(-1)).max())
    # stored (misleading) cumulative explained_variance_ratio within retained K
    stored_cum = float(np.cumsum(npz["explained_variance_ratio"])[-1] * 100.0)
    return dict(K=K, ortho_err=ortho_err, var_capt=var_capt, rel_rms=rel_rms,
               rmse=rmse, max_vertex_l2=max_vertex_l2, stored_cum=stored_cum)


def main(out_csv=OUT_CSV):
    rows = []
    # per-action
    for a in ACTIONS:
        deltas, F = load_clip_deltas(a)
        npz = np.load(os.path.join(PCA, f"pca_{a}.npz"))
        m = adequacy(deltas, npz)
        m.update(action=a, frames=F)
        rows.append(m)

    # Categories: each action's own-rest deltas concatenated, projected on the shared basis
    cat_deltas = np.concatenate([load_clip_deltas(a)[0] for a in ACTIONS], axis=0)
    cat_frames = cat_deltas.shape[0]
    npz_cat = np.load(os.path.join(PCA, "pca_Categories.npz"))
    m = adequacy(cat_deltas, npz_cat)
    m.update(action="Categories", frames=cat_frames)
    rows.append(m)

    # write CSV
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    cols = ["action", "frames", "K", "var_capt", "rel_rms", "rmse", "max_vertex_l2",
            "stored_cum", "ortho_err"]
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    # print Markdown
    print("WROTE", out_csv)
    print()
    print("| Action | Clip frames | K | Variance captured | Rel. RMS err | RMSE (units) | Max vertex L2 | Stored cum. ratio* |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['action']} | {r['frames']} | {r['K']} | {r['var_capt']:.3f}% | "
              f"{r['rel_rms']:.3f}% | {r['rmse']:.5f} | {r['max_vertex_l2']:.5f} | {r['stored_cum']:.2f}% |")
    print()
    print("*Stored cum. ratio = cumulative explained_variance_ratio in the .npz "
          "(normalised WITHIN the retained K); shown only to demonstrate it is ~100% "
          "for every action and therefore cannot justify K on its own.")
    print()
    print("Max orthonormality error across bases:", max(r["ortho_err"] for r in rows))


if __name__ == "__main__":
    main()
