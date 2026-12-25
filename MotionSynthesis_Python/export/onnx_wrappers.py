"""The decoder as Unity needs it."""
from __future__ import annotations

import torch.nn as nn


class DecoderWithRestPose(nn.Module):
    """A decoder that gives vertex positions instead of distances from the rest pose.

    The rest pose is part of the exported file, so Unity doesn't need to know about it.
    Export again whenever the decoder changes. The Categories decoder also takes the
    category vector, and that selects the action.
    """

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, latent_input, category_input=None):
        delta = self.decoder(latent_input, category_input)  # (B, T, D)
        # rest_pose is (D,); broadcast over batch and time.
        return delta + self.decoder.rest_pose.unsqueeze(0).unsqueeze(0)
