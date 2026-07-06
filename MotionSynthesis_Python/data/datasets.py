"""Dataset classes for motion-synthesis training."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

MAX_BONES = 100


class Animation(Dataset):
    """Single-action animation clip (bones + mesh)."""

    def __init__(self, bones_matrices, mesh_data, Avg_mesh,
                 character_name="NoName", action_name="NoAction", rest_pose=None):
        self.bones_matrices = bones_matrices
        self.mesh_data = mesh_data
        self.Avg_mesh = Avg_mesh
        self.withcategories = False
        self.character_name = character_name
        self.action_name = action_name
        self.rest_pose = rest_pose if rest_pose is not None else mesh_data[0]

    def __len__(self):
        return 1

    def __getitem__(self, _):
        return (self.bones_matrices, self.mesh_data, self.Avg_mesh,
                self.character_name, self.action_name)


class AnimationCategory(Dataset):
    """Animation clip with a one-hot category vector."""

    def __init__(self, bones_matrices, mesh_data, Avg_mesh, category_vector,
                 character_name="NoName", action_name="NoAction", rest_pose=None):
        self.bones_matrices = bones_matrices
        self.mesh_data = mesh_data
        self.Avg_mesh = Avg_mesh
        self.category_vector = category_vector
        self.withcategories = True
        self.character_name = character_name
        self.action_name = action_name
        self.rest_pose = rest_pose if rest_pose is not None else mesh_data[0]

    def __len__(self):
        return 1

    def __getitem__(self, _):
        category_tensor = torch.tensor(self.category_vector)
        return (self.bones_matrices, self.mesh_data, self.Avg_mesh,
                category_tensor, self.character_name, self.action_name)


class MeshVerticesDataset(Dataset):
    """Loads a ``.npy`` file of shape ``(T, V, 3)`` and flattens to ``(T, V*3)``."""

    def __init__(self, filename):
        self.data, self.frames, self.vertices, self.values = self._load(filename)

    @staticmethod
    def _load(filepath):
        arr = np.load(filepath)
        num_frames, num_vertices, num_values = arr.shape
        data = torch.from_numpy(arr).view(num_frames, -1)
        return data, num_frames, num_vertices, num_values

    def __len__(self):
        return self.frames

    def __getitem__(self, index):
        return self.data[index]


class InputData(Dataset):
    """Loads bone-transform ``.npy`` and pads/truncates to ``MAX_BONES``."""

    def __init__(self, filename):
        self.data, self.frames, self.bones, self.values = self._load(filename)

    @staticmethod
    def _load(filename):
        arr = np.load(filename)

        if arr.ndim == 4:
            F, B, M1, M2 = arr.shape
            if (M1, M2) != (4, 4):
                raise ValueError(f"Expected last two dims (4,4), got {(M1, M2)}")
            arr = arr.reshape(F, B, 16)
        elif arr.ndim == 3:
            F, B, V = arr.shape
            if V != 16:
                raise ValueError(f"Expected last dim 16, got {V}")
        else:
            raise ValueError(f"Unsupported bones shape {arr.shape}")

        num_frames, num_bones, num_values = arr.shape

        # every rig is forced to MAX_BONES so the input width is fixed - extra
        # bones are dropped and missing ones are zero-padded, because the LSTM input
        # size is baked into the checkpoints; a variable count would otherwise fail to load.
        if num_bones > MAX_BONES:
            arr = arr[:, :MAX_BONES, :]
        elif num_bones < MAX_BONES:
            padded = np.zeros((num_frames, MAX_BONES, num_values), dtype=arr.dtype)
            padded[:, :num_bones, :] = arr
            arr = padded

        num_bones = MAX_BONES
        data = torch.from_numpy(arr).view(num_frames, -1)
        return data, num_frames, num_bones, num_values

    def __len__(self):
        return self.frames

    def __getitem__(self, index):
        return self.data[index]


class CustomDataset(Dataset):
    """Wraps a list of Animation / AnimationCategory objects for DataLoader."""

    def __init__(self, list_of_samples):
        self.list_of_samples = list_of_samples

    def __len__(self):
        return len(self.list_of_samples)

    def __getitem__(self, idx):
        s = self.list_of_samples[idx]
        bones = s.bones_matrices
        mesh_first = s.rest_pose
        mesh = s.mesh_data
        avg = s.Avg_mesh
        if s.withcategories:
            cat = torch.tensor(s.category_vector)
            return bones, mesh_first, mesh, avg, cat, s.action_name
        return bones, mesh_first, mesh, avg
