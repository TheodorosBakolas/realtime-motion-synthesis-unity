"""Decoder: LSTM head + optional FiLM conditioning + PCA-subspace reconstruction.

The decoder predicts mesh deltas in a K-dimensional PCA subspace and expands
them back to full vertex space via the stored orthonormal basis. Category models
add FiLM modulation (per-feature scale/shift) from the category vector.
"""
import numpy as np
import torch
import torch.nn as nn

from models.film import FiLMGenerator


class Decoder(nn.Module):
    def __init__(self, hidden_size, num_layers, pca_basis,
                 category_size=None, fc_hidden=128):
        super().__init__()
        self.category_size = category_size

        self.lstm = nn.LSTM(hidden_size * 2, hidden_size * 2, num_layers, batch_first=True)
        self.input_decoder = nn.Linear(hidden_size * 2, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.film = FiLMGenerator(category_size, hidden_size) if category_size is not None else None

        # PCA subspace: delta = coeffs @ V_pca + mean_delta ; output = rest_pose + delta.
        V_pca = pca_basis["V_pca"]           # (K, D)
        mean_delta = pca_basis["mean_delta"]  # (D,)
        K = V_pca.shape[0]
        # Scale basis rows by sqrt(explained_variance) so that the expected decoder
        # coefficients stay O(1), which avoids the highest-variance PCA direction
        # dominating the reconstruction loss.
        if "explained_variance" in pca_basis:
            sigma = np.sqrt(np.maximum(pca_basis["explained_variance"], 1e-10))
            V_pca = V_pca * sigma[:, np.newaxis]
        self.register_buffer("V_pca", torch.tensor(V_pca, dtype=torch.float32))
        self.register_buffer("mean_delta", torch.tensor(mean_delta, dtype=torch.float32))
        self.register_buffer("rest_pose", torch.tensor(pca_basis["rest_pose"], dtype=torch.float32))

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, fc_hidden),
            nn.GELU(),
            nn.Linear(fc_hidden, K),
        )

    def forward(self, decoder_input, category=None):
        output, _ = self.lstm(decoder_input)
        output = self.input_decoder(output)    # (B, T, H)
        output = self.layer_norm(output)       # (B, T, H)

        if self.film is not None and category is not None:
            gamma, beta = self.film(category)  # each (B, H)
            output = gamma.unsqueeze(1) * output + beta.unsqueeze(1)

        output = self.fc(output)               # (B, T, K)
        return output @ self.V_pca + self.mean_delta  # (B, T, D)
