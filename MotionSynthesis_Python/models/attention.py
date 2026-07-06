import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameLevelCrossAttention(nn.Module):
    """Per-frame cross-attention over encoder + first-pose features.

    Produces (B, T, 2H) so every decoder step gets a unique context: each frame
    position attends to the full encoder sequence via scaled dot-product
    attention with Q/K/V projections.
    """

    def __init__(self, feature_dim):
        super().__init__()
        dim = feature_dim * 2  # combined encoder + first_pose dimension
        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)
        # Divide scores by sqrt(dim) so that large dot products do not push softmax
        # into saturated regions with vanishing gradients (standard scaled attention).
        self.scale = dim ** 0.5

    def forward(self, encoder_output, encoder_first_pose):
        combined = torch.cat((encoder_output, encoder_first_pose), dim=-1)  # (B, T, 2H)

        Q = self.query_proj(combined)   # (B, T, 2H)
        K = self.key_proj(combined)     # (B, T, 2H)
        V = self.value_proj(combined)   # (B, T, 2H)

        # scores is (B, T, T), so memory grows with T^2 - fine for our short
        # clips, but it would be the first thing to chunk to avoid OOM on long sequences.
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (B, T, T)
        attn_weights = F.softmax(scores, dim=-1)                # (B, T, T)
        context = torch.bmm(attn_weights, V)                    # (B, T, 2H)

        return context
