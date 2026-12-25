"""The clips and how the training reads them."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

MAX_BONES = 100


class Animation:
    """One clip: the bones and the mesh of every frame.

    ``bones_matrices`` is (T, 1600), ``mesh_data`` is (T, V*3) and ``Avg_mesh`` is (V, 3).
    Only clips for the Categories model have a ``category_vector``.
    """

    def __init__(self, bones_matrices, mesh_data, Avg_mesh, character_name="NoName",
                 action_name="NoAction", rest_pose=None, category_vector=None):
        self.bones_matrices = bones_matrices
        self.mesh_data = mesh_data
        self.Avg_mesh = Avg_mesh
        self.character_name = character_name
        self.action_name = action_name
        self.rest_pose = rest_pose if rest_pose is not None else mesh_data[0]
        self.category_vector = category_vector

    def model_input(self, device):
        """The bones and the first pose, as a batch of one."""
        return self.bones_matrices.unsqueeze(0).to(device), self.rest_pose.unsqueeze(0).to(device)


def load_mesh(path):
    """Vertices of every frame, (T, V, 3) in the file and (T, V*3) here."""
    mesh = torch.from_numpy(np.load(path)).float()
    return mesh.flatten(start_dim=1)


def load_bones(path):
    """Bone matrices of every frame as (T, 1600): room for 100 bones with 16 numbers each.

    The width is fixed because the size of the network depends on it. Missing bones are
    zeros and extra ones are dropped. The file holds (T, B, 4, 4) or (T, B, 16).
    """
    bones = np.load(path)
    if bones.ndim == 4 and bones.shape[2:] == (4, 4):
        bones = bones.reshape(*bones.shape[:2], 16)
    if bones.ndim != 3 or bones.shape[2] != 16:
        raise ValueError(f"Expected bones of shape (T, B, 4, 4) or (T, B, 16), got {bones.shape}")

    bones = bones[:, :MAX_BONES]
    padded = np.zeros((len(bones), MAX_BONES, 16), dtype=np.float32)
    padded[:, :bones.shape[1]] = bones
    return torch.from_numpy(padded).flatten(start_dim=1)


class CustomDataset(Dataset):
    """Hands the clips to a DataLoader, as (bones, first pose, mesh, average mesh).

    Clips with a category add their category vector and the name of the action.
    """

    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        clip = self.clips[index]
        item = (clip.bones_matrices, clip.rest_pose, clip.mesh_data, clip.Avg_mesh)
        if clip.category_vector is None:
            return item
        return (*item, torch.tensor(clip.category_vector), clip.action_name)
