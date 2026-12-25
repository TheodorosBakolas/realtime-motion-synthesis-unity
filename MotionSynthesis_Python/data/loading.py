"""Loads the clips and the shape of the character from .npy files."""
from __future__ import annotations

import os
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch

from data.datasets import Animation, load_bones, load_mesh
from training.losses import (
    build_laplacian_matrix,
    build_edges_from_faces,
    compute_rest_edge_lengths,
    mesh_volume_from_faces_torch,
)


class MeshGeometry(NamedTuple):
    """The shape of a character at rest, which the geometry losses compare with."""

    faces: torch.Tensor         # (F, 3) vertex numbers
    rest_pose: torch.Tensor     # (V, 3)
    num_vertices: int
    volume: torch.Tensor        # scalar
    laplacian: torch.Tensor     # (V, V)
    edges: torch.Tensor         # (E, 2) vertex numbers
    edge_lengths: torch.Tensor  # (E,)


def _find_clip_files(folder_path):
    """Paths of the bone and mesh files of one clip, None for a missing one."""
    bone_file = mesh_file = None
    for file in os.listdir(folder_path):
        if "bone_transforms" in file:
            bone_file = os.path.join(folder_path, file)
        elif "deformed_vertices" in file:
            mesh_file = os.path.join(folder_path, file)
    return bone_file, mesh_file


def load_animations_from_folders(base_path, device):
    """Load every clip below ``base_path``, as a dict from action name to its clips."""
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

        bone_file, mesh_file = _find_clip_files(folder_path)
        if bone_file is None or mesh_file is None:
            print(f"[SKIP] {folder}: no bone_transforms or deformed_vertices file")
            continue

        bones, mesh = load_bones(bone_file), load_mesh(mesh_file)
        average_mesh = mesh.view(len(mesh), -1, 3).mean(dim=0).to(device)  # (V, 3)
        animations[action_name].append(
            Animation(bones, mesh, average_mesh, character_name, action_name))
        print(f"Loaded {folder} (bones={bones.shape}, mesh={mesh.shape})")

    print(f"All folders loaded ({sum(len(v) for v in animations.values())} clips)")
    return animations


def get_geometry_data_for_animation(animation, device, base_npy_path="npy_files/Paladin"):
    """The MeshGeometry of the character in ``animation``, from the clip's own folder."""
    clip_name = f"{animation.character_name}_{animation.action_name}"
    base_filepath = os.path.join(base_npy_path, clip_name, clip_name + "_")
    faces = torch.tensor(np.load(base_filepath + "faces.npy"), dtype=torch.long, device=device)
    rest_pose = torch.tensor(np.load(base_filepath + "rest_vertices.npy"),
                             dtype=torch.float32, device=device)
    num_vertices = rest_pose.shape[0]
    edges = build_edges_from_faces(faces)

    return MeshGeometry(
        faces=faces,
        rest_pose=rest_pose,
        num_vertices=num_vertices,
        volume=mesh_volume_from_faces_torch(rest_pose, faces),
        laplacian=build_laplacian_matrix(num_vertices, faces.cpu()).to(device),
        edges=edges,
        edge_lengths=compute_rest_edge_lengths(rest_pose, edges),
    )
