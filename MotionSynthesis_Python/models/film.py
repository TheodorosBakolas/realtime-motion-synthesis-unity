"""Feature-wise Linear Modulation (FiLM) for category conditioning.

Reference: Perez et al., "FiLM: Visual Reasoning with a General Conditioning
Layer", AAAI 2018.
"""
import torch.nn as nn


class FiLMGenerator(nn.Module):
    """Generates per-feature scale (gamma) and shift (beta) from a category vector.

    Accepts float category vectors (one-hot or blended) so that latent-space
    interpolation between categories continues to work.
    """

    def __init__(self, category_size, feature_dim):
        super().__init__()
        self.film = nn.Sequential(
            nn.Linear(category_size, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim * 2),  # first half = gamma, second half = beta
        )
        # Zero the last layer so that gamma starts at 1 and beta at 0: the untrained
        # FiLM is then exactly identity, which avoids breaking older checkpoints on load.
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.film[-1].bias.data[:feature_dim] = 1.0  # gamma initialized to 1

    def forward(self, category_vector):
        """category_vector (B, category_size) float -> gamma, beta each (B, feature_dim)."""
        out = self.film(category_vector)       # (B, feature_dim * 2)
        gamma, beta = out.chunk(2, dim=-1)
        return gamma, beta
