"""The original interval CNN baseline with a dedicated amplitude-only width head."""

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class IntervalCNNConfig:
    cnn_in_channels: int = 10
    cnn_window: int = 20
    cnn_channels: tuple[int, int] = (32, 64)
    cnn_kernel_size: int = 5
    cnn_output_dim: int = 64
    cnn_pool_size: int = 5
    width_specialist_channels: tuple[int, ...] = (5,)
    width_specialist_hidden_dim: int = 32
    width_specialist_scale: float = 0.01
    clusterwise_half_range_epsilon: float = 1e-6
    mlp_hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.1

    @classmethod
    def from_training_config(cls, saved):
        """Read both the compact configuration and older full-experiment checkpoints."""
        variant = dict(model_variant="cnn_only", cnn_normalization="none",
                       cnn_pooling="global_avg", prediction_mode="bounds",
                       center_head_mode="fusion_mlp", width_specialist=True,
                       width_specialist_multiscale=False, width_state_features=False,
                       volatility_auxiliary=False, volatility_conditioning=False)
        for name, expected in variant.items():
            if saved.get(name, expected) != expected:
                raise ValueError(f"This interval CNN benchmark requires {name}={expected!r}")
        return cls(**{f.name: saved[f.name] for f in fields(cls) if f.name in saved})


class CenterEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        first, second = cfg.cnn_channels
        kernel, padding = cfg.cnn_kernel_size, cfg.cnn_kernel_size // 2
        # Identity layers preserve the original checkpoint's convolution indices.
        self.encoder = nn.Sequential(
            nn.Conv1d(cfg.cnn_in_channels, first, kernel, padding=padding),
            nn.Identity(), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Conv1d(first, second, kernel, padding=padding),
            nn.Identity(), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Linear(second, cfg.cnn_output_dim), nn.ReLU(), nn.Dropout(cfg.dropout)
        )

    def forward(self, x):
        return self.projection(self.encoder(x))


class WidthExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channels = tuple(cfg.width_specialist_channels)
        self.scale = cfg.width_specialist_scale
        kernel, padding = cfg.cnn_kernel_size, cfg.cnn_kernel_size // 2
        self.temporal = nn.Sequential(
            nn.Conv1d(len(self.channels), 16, kernel, padding=padding),
            nn.ReLU(), nn.MaxPool1d(cfg.cnn_pool_size), nn.Flatten(),
        )
        n_steps = (cfg.cnn_window + 2 * padding - kernel + 1) // cfg.cnn_pool_size
        self.regressor = nn.Sequential(
            nn.Linear(16 * n_steps + 4 * len(self.channels), cfg.width_specialist_hidden_dim),
            nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.width_specialist_hidden_dim, 1),
        )
        nn.init.zeros_(self.regressor[-1].weight)
        nn.init.constant_(self.regressor[-1].bias, 0.3)

    def forward(self, x):
        series = x[:, self.channels, :]
        temporal = self.temporal(series)
        summary = torch.cat([series[:, :, -1], series.mean(-1), series.amax(-1),
                             series.std(-1, unbiased=False)], dim=1)
        raw = self.regressor(torch.cat([temporal, summary], dim=1)).squeeze(-1)
        return self.scale * F.softplus(raw)


class IntervalCNN(nn.Module):
    """Fit center and half-range jointly, and return the two implied endpoints."""

    def __init__(self, config=None):
        super().__init__()
        cfg = IntervalCNNConfig.from_training_config(config or {})
        self.cnn = CenterEncoder(cfg)
        self.width_specialist = WidthExpert(cfg)
        self.width_floor = cfg.clusterwise_half_range_epsilon
        layers = []
        inputs = cfg.cnn_output_dim
        for hidden in cfg.mlp_hidden_dims:
            layers.extend([nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(cfg.dropout)])
            inputs = hidden
        self.head = nn.Sequential(*layers, nn.Linear(inputs, 1))

    def forward(self, features, return_aux=False):
        center = self.head(self.cnn(features)).squeeze(-1)
        half = self.width_specialist(features) + self.width_floor
        bounds = torch.stack([center - half, center + half], dim=1)
        if return_aux:
            return bounds, {"global_center": center, "global_half_range": half}
        return bounds
