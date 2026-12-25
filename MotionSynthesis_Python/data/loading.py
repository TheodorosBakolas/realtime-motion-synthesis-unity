from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import torch

from data.datasets import Animation, InputData, MeshVerticesDataset
from training.losses import (
    build_laplacian_matrix,
    build_edges_from_faces,
    compute_rest_edge_lengths,
    mesh_volume_from_faces_torch,
)


def AvgMeshVerticesCalculation(mesh_data, device):
    data = mesh_data.data if hasattr(mesh_data, "data") else mesh_data
    verts = data.view(data.shape[0], -1, 3)         # (T, V, 3)
    avg = torch.mean(verts, dim=0).to(device)        # (V, 3)
    return avg


def load_animations_from_folders(base_path, device):
    animations: dict[str, list[Animation]] = defaultdict(list)

    for folder in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder)
        if not os.path.isdir(folder_path):
            continue

        # folder names are assumed to be <Character>_<Action>; extra underscores are
        # dropped because we keep only the first token as character, last as action.
        name_splits = folder.split("_")
        character_name = name_splits[0]
        action_name = name_splits[-1]

        bone_file = None
        mesh_file = None
        for file in os.listdir(folder_path):
            if "bone_names" in file:
                continue
            if "bone_transforms" in file:
                bone_file = os.path.join(folder_path, file)
            elif "deformed_vertices" in file:
                mesh_file = os.path.join(folder_path, file)

        if bone_file is None or mesh_file is None:
            # TODO: warn here instead of skipping silently, so a half-exported clip
            # (missing bones or mesh) is not quietly dropped from the training set.
            continue

        bones = InputData(bone_file)
        mesh = MeshVerticesDataset(mesh_file)
        avg = AvgMeshVerticesCalculation(mesh, device)

        sample = Animation(
            bones.data.float(),
            mesh.data.float(),
            avg,
            character_name,
            action_name,
        )
        animations[action_name].append(sample)
        print(f"Loaded {folder} (bones={bones.data.shape}, mesh={mesh.data.shape})")

    print(f"All folders loaded ({sum(len(v) for v in animations.values())} clips)")
    return animations


def load_obj_data(mesh_file):
    """Load an OBJ mesh and return geometry arrays + sparse Laplacian.

    Returns
    -------
    vertices : (V, 3) ndarray
    faces : (F, 3) ndarray
    face_normals : (F, 3) ndarray
    vertex_normals : (V, 3) ndarray
    L_tensor : sparse Tensor (V, V)
    """
    import trimesh
    from scipy.sparse import coo_matrix

    mesh_model = trimesh.load(mesh_file, process=False)
    if isinstance(mesh_model, trimesh.Scene):
        # a multi-object OBJ is silently merged into one mesh - fine for our
        # single-character exports, but per-object grouping would be lost otherwise.
        mesh_model = trimesh.util.concatenate(list(mesh_model.geometry.values()))

    vertices = mesh_model.vertices
    faces = mesh_model.faces
    face_normals = mesh_model.face_normals
    vertex_normals = mesh_model.vertex_normals

    G = mesh_model.vertex_adjacency_graph
    # Each edge is listed once, so add it in both directions.
    edges = np.array(list(G.edges()))
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float32)
    num_vertices = len(vertices)
    adj = coo_matrix((data, (rows, cols)), shape=(num_vertices, num_vertices))

    deg = np.array(adj.sum(axis=1)).flatten()
    L_sp = adj.copy()
    L_sp.data = -L_sp.data
    L_sp.setdiag(deg)

    L_tensor = torch.sparse_coo_tensor(
        torch.tensor(np.stack([L_sp.row, L_sp.col]), dtype=torch.long),
        torch.tensor(L_sp.data, dtype=torch.float32),
        (num_vertices, num_vertices),
    ).coalesce()

    return vertices, faces, face_normals, vertex_normals, L_tensor


def get_geometry_data_for_animation(animation_sample, device, base_npy_path="npy_files/Paladin"):
    """Load faces, rest pose, Laplacian, edges, and initial volume for an animation.

    Parameters
    ----------
    animation_sample : Animation or AnimationCategory
    device : torch.device
    base_npy_path : str - root path containing character/action subfolders

    Returns
    -------
    tuple of (faces_tensor, rest_pose_tensor, num_vertices, initial_volume,
              L, edges, rest_edge_lengths)
    """
    character_path = animation_sample.character_name + "_" + animation_sample.action_name
    base_filepath = os.path.join(base_npy_path, character_path, character_path + "_")

    faces = np.load(base_filepath + "faces.npy")
    rest_pose = np.load(base_filepath + "rest_vertices.npy")

    faces_tensor = torch.tensor(faces, dtype=torch.long, device=device)
    rest_pose_tensor = torch.tensor(rest_pose, dtype=torch.float32, device=device)

    initial_volume = mesh_volume_from_faces_torch(rest_pose_tensor, faces_tensor)
    num_vertices = rest_pose.shape[0]
    L = build_laplacian_matrix(num_vertices, faces).to(device)
    edges = build_edges_from_faces(faces_tensor)
    rest_edge_lengths = compute_rest_edge_lengths(rest_pose_tensor, edges)

    return faces_tensor, rest_pose_tensor, num_vertices, initial_volume, L, edges, rest_edge_lengths
