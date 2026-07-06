"""ONNX export wrappers for the decoder.

Why they exist: the training decoder emits a PCA-space delta, but the runtime
(Unity Sentis) wants absolute vertex positions. These wrappers add the baked rest
pose inside the graph so the consumer never has to. ``DecoderWithRestPose`` handles
one action. ``CategoriesDecoderWithRestPose`` does the same for the unified model,
where the rest pose is blended from the one-hot category vector.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DecoderWithRestPose(nn.Module):
    """Per-action decoder that outputs absolute positions instead of a delta.

    The wrapped decoder predicts a PCA-space delta; we add its frozen rest-pose
    buffer here. The rest pose is baked at export time, so the graph must be
    re-exported whenever the underlying decoder changes.
    """

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, latent_input: torch.Tensor) -> torch.Tensor:
        delta = self.decoder(latent_input)  # (B, T, D)
        # rest_pose is (D,); broadcast over batch and time so the sum is absolute.
        return delta + self.decoder.rest_pose.unsqueeze(0).unsqueeze(0)


class CategoriesDecoderWithRestPose(nn.Module):
    """Categories decoder variant that also outputs absolute positions.

    Same idea as :class:`DecoderWithRestPose`, but the rest pose here is whatever
    the category-conditioned decoder bakes in, so the one-hot ``category_input``
    selects (or blends) the right one.
    """

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, latent_input: torch.Tensor,
                category_input: torch.Tensor) -> torch.Tensor:
        delta = self.decoder(latent_input, category_input)  # (B, T, D)
        return delta + self.decoder.rest_pose.unsqueeze(0).unsqueeze(0)
