"""A tiny character for the tests: a cube with 8 corners, moved by 3 bones."""
import copy
import math
import os

import numpy as np
import torch
import torch.nn as nn

from data.datasets import MAX_BONES
from data.loading import get_geometry_data_for_animation, load_animations_from_folders
from models import MotionSynthesisModel

NUM_BONES = 3
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32)
# Two triangles per side, all seen counterclockwise from outside.
FACES = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])
FRAMES = {"Walk": 10, "Jump": 14, "Turn": 12, "LookOverShoulder": 8}


def turned(angle):
    """A 4x4 matrix that turns around the z axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)


def write_clip(base_path, action, num_frames):
    """Save a clip the way the Blender add-on does: the cube turns and rises."""
    folder = os.path.join(base_path, f"Paladin_{action}")
    os.makedirs(folder)
    bones = np.zeros((num_frames, NUM_BONES, 4, 4), dtype=np.float32)
    mesh = np.zeros((num_frames, len(CORNERS), 3), dtype=np.float32)
    for frame in range(num_frames):
        share = frame / (num_frames - 1)
        transform = turned(share * len(action) / 8)
        transform[2, 3] = share
        bones[frame] = [transform @ turned(0.1 * bone) for bone in range(NUM_BONES)]
        mesh[frame] = CORNERS @ transform[:3, :3].T + transform[:3, 3]
    prefix = os.path.join(folder, f"Paladin_{action}")
    np.save(f"{prefix}_bone_transforms.npy", bones)
    np.save(f"{prefix}_deformed_vertices.npy", mesh)
    np.save(f"{prefix}_rest_vertices.npy", CORNERS)
    np.save(f"{prefix}_faces.npy", FACES)


def write_character(base_path):
    for action, num_frames in FRAMES.items():
        write_clip(base_path, action, num_frames)


def load_clip(base_path, action="Walk"):
    """The clip and the geometry of an action, on the CPU."""
    clip = load_animations_from_folders(base_path, torch.device("cpu"))[action][0]
    return clip, get_geometry_data_for_animation(clip, torch.device("cpu"), base_path)


def with_category(clip, category_vector):
    clip = copy.copy(clip)
    clip.category_vector = category_vector
    return clip


class StoredMesh(nn.Module):
    """Stands in for the network: it returns the mesh it holds, and training changes that mesh."""

    def __init__(self, mesh):
        super().__init__()
        self.mesh = nn.Parameter(mesh.clone())

    def forward(self, bones, first_pose, category=None):
        self.category = category
        return self.mesh[:bones.shape[1]].unsqueeze(0)

    def count_parameters(self):
        return self.mesh.numel()


def small_model(category_size=None):
    """An untrained network for the cube, on the CPU and without dropout."""
    size = CORNERS.size
    basis = {
        "V_pca": np.eye(5, size, dtype=np.float32),
        "mean_delta": np.full(size, 0.1, dtype=np.float32),
        "rest_pose": CORNERS.flatten(),
    }
    return MotionSynthesisModel(
        input_size=MAX_BONES * 16, hidden_size=8, num_layers=1, output_size=size, pca_basis=basis,
        category_size=category_size, fc_hidden=6, proj_dim=7,
    ).eval()
