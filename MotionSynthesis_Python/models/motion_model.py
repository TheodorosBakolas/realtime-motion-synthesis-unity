"""The lstm_attn_pca motion synthesis model and its checkpoint loader.

``MotionSynthesisModel`` wires the fixed lstm_attn_pca architecture:
bone encoder + first-pose encoder -> frame-level cross-attention -> PCA decoder,
with optional FiLM conditioning for the Categories model. The output is the rest
pose plus the decoded delta.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

from models.encoder import BoneEncoder, FirstPoseEncoder
from models.attention import FrameLevelCrossAttention
from models.decoder import Decoder


class MotionSynthesisModel(nn.Module):
    """Encoder-decoder motion synthesis model (lstm_attn_pca).

    Parameters
    ----------
    input_size : int
        Bone-input feature dimension (e.g. 1600 for 100 bones x 16).
    hidden_size : int
        LSTM hidden dimension.
    num_layers : int
        LSTM depth.
    output_size : int
        Full vertex output ``num_vertices * 3`` (e.g. 23475).
    pca_basis : dict
        PCA arrays for the decoder (``V_pca``, ``mean_delta``, ``rest_pose``).
    device : str or torch.device or None
        Optional device hint.
    category_size : int or None
        Number of action categories; ``None`` for a per-action model, an int
        (e.g. 4) enables FiLM conditioning (the Categories model).
    """

    def __init__(self, input_size, hidden_size, num_layers, output_size, pca_basis,
                 device=None, category_size=None, fc_hidden=128, proj_dim=128,
                 encoder_dropout=0.05, first_pose_dropout=0.1):
        super().__init__()
        self.device = device
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.category_size = category_size

        self.encoder = BoneEncoder(input_size, hidden_size, num_layers, device,
                                   dropout=encoder_dropout)
        self.encoder_firstPose = FirstPoseEncoder(output_size, hidden_size, num_layers, device,
                                                  proj_dim=proj_dim, dropout=first_pose_dropout)
        self.attention = FrameLevelCrossAttention(hidden_size)
        self.decoder = Decoder(hidden_size, num_layers, pca_basis,
                               category_size=category_size, fc_hidden=fc_hidden)

    def forward(self, input_bone, first_frame_pose, category_vector=None):
        """input_bone (B,T,input_size), first_frame_pose (B,output_size),
        optional category_vector (B,C) -> absolute vertices (B,T,output_size)."""
        latent = self.encode(input_bone, first_frame_pose)             # (B, T, 2H)
        delta = self.decoder(latent, category=category_vector)         # (B, T, D)

        rest = self.decoder.rest_pose.unsqueeze(0).unsqueeze(0)         # (1, 1, D)
        return rest + delta

    def encode(self, input_bone, first_frame_pose):
        """The numbers the decoder works on: one row per frame, (B, T, 2H).

        Blending mixes them, and Unity gets them ready-made.
        """
        encoder_output, _ = self.encoder(input_bone)                              # (B, T, H)
        first_pose = self.encoder_firstPose(first_frame_pose)                     # (B, H)
        first_pose = first_pose.unsqueeze(1).expand(-1, input_bone.size(1), -1)   # (B, T, H)
        return self.attention(encoder_output, first_pose)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_checkpoint(path: str, device="cpu", pca_basis=None) -> MotionSynthesisModel:
    """Load a deployed lstm_attn_pca checkpoint into a ``MotionSynthesisModel``.

    Layer sizes and whether the checkpoint has Categories (FiLM) conditioning are
    read from the weights. The PCA buffers are restored from the checkpoint
    itself, so ``pca_basis`` is optional.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    raw = torch.load(path, map_location=device, weights_only=False)
    # layer sizes are inferred from the fixed lstm_attn_pca key names below
    # (encoder.lstm.*, decoder.*), so a checkpoint from a different architecture will
    # KeyError here instead of loading into a silently mis-sized model.
    state_dict = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}

    enc_ih = state_dict["encoder.lstm.weight_ih_l0"]
    hidden_size = enc_ih.shape[0] // 4
    input_size = enc_ih.shape[1]
    num_layers = 0
    while f"encoder.lstm.weight_ih_l{num_layers}" in state_dict:
        num_layers += 1
    output_size = state_dict["encoder_firstPose.proj.0.weight"].shape[1]
    fc_hidden = state_dict["decoder.fc.0.weight"].shape[0]
    proj_dim = state_dict["encoder_firstPose.proj.0.weight"].shape[0]
    film_w = state_dict.get("decoder.film.film.0.weight")
    category_size = film_w.shape[1] if film_w is not None else None

    # Zero-init PCA buffers sized from the checkpoint; load_state_dict then
    # restores the real V_pca / mean_delta / rest_pose, so no external basis
    # is required to reconstruct the deployed model.
    if pca_basis is None:
        K, D = state_dict["decoder.V_pca"].shape
        pca_basis = {
            "V_pca": np.zeros((K, D), np.float32),
            "mean_delta": np.zeros(D, np.float32),
            "rest_pose": np.zeros(D, np.float32),
        }

    model = MotionSynthesisModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=output_size,
        pca_basis=pca_basis,
        device=device,
        category_size=category_size,
        fc_hidden=fc_hidden,
        proj_dim=proj_dim,
    )
    model.load_state_dict(state_dict, strict=True)
    return model.to(device)
