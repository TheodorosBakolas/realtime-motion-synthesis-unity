"""Encoder modules for bone-movement and first-pose encoding."""
import torch
import torch.nn as nn


class BoneEncoder(nn.Module):
    """Bone-movement encoder: input LayerNorm + LSTM."""

    def __init__(self, input_size, hidden_size, num_layers, device=None, dropout=0.05):
        super().__init__()
        self.device = device
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.input_size = input_size

        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # PyTorch only applies LSTM dropout between stacked layers, so zero it for
            # a single layer to avoid the "dropout expects num_layers>1" warning.
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor):
        # assert the input contract up front because a wrong dtype or shape
        # otherwise fails deep inside cuDNN's LSTM with an opaque error.
        assert x.dim() == 3, f"Expected 3D (B,T,F), got {x.shape}"
        assert x.size(-1) == self.input_size, f"Got F={x.size(-1)}, expected {self.input_size}"
        assert x.dtype == torch.float32, f"Expected float32, got {x.dtype}"

        x = self.input_norm(x.contiguous())
        h0 = x.new_zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = x.new_zeros(self.num_layers, x.size(0), self.hidden_size)
        return self.lstm(x, (h0, c0))


class FirstPoseEncoder(nn.Module):
    """First-pose encoder: two projection blocks + final LayerNorm."""

    def __init__(self, input_size, hidden_size, num_layers, device=None,
                 proj_dim=128, dropout=0.1):
        super().__init__()
        self.device = device
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.proj_dim = proj_dim

        self.proj = nn.Sequential(
            nn.Linear(input_size, proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        return self.proj(input_data)
