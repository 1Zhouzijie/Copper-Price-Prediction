"""PyTorch implementation of the CNN + three-GAE copper interval model."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import (
    CNN_FEATURE_DIM,
    CNN_WINDOW,
    NODE_FEATURE_DIM,
    WIDTH_STATE_FEATURE_DIM,
    default_graph_specs,
)


@dataclass(frozen=True)
class CopperIntervalPredictorConfig:
    """Model hyperparameters for the copper interval predictor."""

    cnn_in_channels: int = CNN_FEATURE_DIM
    cnn_window: int = CNN_WINDOW
    cnn_channels: tuple[int, int] = (32, 64)
    cnn_kernel_size: int = 5
    cnn_output_dim: int = 64
    cnn_pooling: str = "global_avg"
    cnn_pool_size: int = 5
    cnn_normalization: str = "batch"
    model_variant: str = "hybrid"
    center_head_mode: str = "fusion_mlp"
    center_specialist_channels: tuple[int, ...] = (0, 1, 2, 3, 4)
    center_specialist_hidden_channels: int = 16
    center_specialist_kernel_size: int = 3
    paper_center_pooling: str = "max"
    node_feature_dim: int = NODE_FEATURE_DIM
    gae_hidden_dim: int = 32
    gae_embedding_dim: int = 16
    graph_encoder: str = "gcn"
    gat_heads: int = 4
    gat_attention_dropout: float = 0.1
    gat_negative_slope: float = 0.2
    gat_use_edge_weights: bool = True
    fusion_mode: str = "concat"
    branch_attention_dim: int = 32
    volatility_auxiliary: bool = False
    volatility_conditioning: bool = False
    prediction_mode: str = "bounds"
    width_specialist: bool = False
    width_specialist_channels: tuple[int, ...] = (4, 5, 6, 7)
    width_specialist_hidden_dim: int = 32
    width_specialist_scale: float = 0.01
    width_specialist_multiscale: bool = False
    width_specialist_windows: tuple[int, ...] = (3, 5, CNN_WINDOW)
    width_specialist_multiscale_fusion: str = "concat"
    width_state_features: bool = False
    width_state_feature_dim: int = WIDTH_STATE_FEATURE_DIM
    width_state_hidden_dim: int = 16
    clusterwise_num_clusters: int = 2
    clusterwise_half_range_epsilon: float = 1e-6
    clusterwise_gate: bool = False
    mlp_hidden_dims: tuple[int, int] = (128, 64)
    dropout: float = 0.1


def normalize_adjacency(adjacency: Tensor, eps: float = 1e-8) -> Tensor:
    """Symmetrically normalize a batched adjacency matrix."""

    degree = adjacency.sum(dim=-1).clamp_min(eps)
    degree_inv_sqrt = degree.pow(-0.5)
    return degree_inv_sqrt.unsqueeze(-1) * adjacency * degree_inv_sqrt.unsqueeze(-2)


class CopperCNN1D(nn.Module):
    """One-dimensional CNN over the time axis of the copper feature matrix."""

    def __init__(self, config: CopperIntervalPredictorConfig) -> None:
        super().__init__()
        padding = config.cnn_kernel_size // 2
        c1, c2 = config.cnn_channels
        if config.cnn_pooling == "global_avg":
            pooling: nn.Module = nn.AdaptiveAvgPool1d(1)
            pooled_steps = 1
        elif config.cnn_pooling == "segmented_max":
            if config.cnn_pool_size < 1:
                raise ValueError("cnn_pool_size must be positive")
            if config.cnn_window < config.cnn_pool_size:
                raise ValueError("cnn_window must be at least cnn_pool_size")
            pooling = nn.MaxPool1d(
                kernel_size=config.cnn_pool_size,
                stride=config.cnn_pool_size,
            )
            pooled_steps = (
                (config.cnn_window - config.cnn_pool_size)
                // config.cnn_pool_size
                + 1
            )
        else:
            raise ValueError(
                "cnn_pooling must be 'global_avg' or 'segmented_max'"
            )

        def normalization_layer(channels: int) -> nn.Module:
            if config.cnn_normalization == "batch":
                return nn.BatchNorm1d(channels)
            if config.cnn_normalization == "none":
                return nn.Identity()
            raise ValueError("cnn_normalization must be 'batch' or 'none'")

        self.encoder = nn.Sequential(
            nn.Conv1d(config.cnn_in_channels, c1, kernel_size=config.cnn_kernel_size, padding=padding),
            normalization_layer(c1),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Conv1d(c1, c2, kernel_size=config.cnn_kernel_size, padding=padding),
            normalization_layer(c2),
            nn.ReLU(),
            pooling,
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * pooled_steps, config.cnn_output_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encode copper matrix.

        Args:
            x: Tensor with shape (batch, 10, 20).
        """

        if x.ndim != 3:
            raise ValueError(f"cnn input must be 3D (batch, features, window), got {tuple(x.shape)}")
        return self.projection(self.encoder(x))


class CopperWidthSpecialist(nn.Module):
    """Predict interval half-range from dedicated volatility channels."""

    def __init__(self, config: CopperIntervalPredictorConfig) -> None:
        super().__init__()
        channels = config.width_specialist_channels
        if not channels:
            raise ValueError("width_specialist_channels must not be empty")
        if min(channels) < 0 or max(channels) >= config.cnn_in_channels:
            raise ValueError("width_specialist_channels contains an invalid index")
        if config.width_specialist_hidden_dim < 1:
            raise ValueError("width_specialist_hidden_dim must be positive")
        if config.width_specialist_scale <= 0:
            raise ValueError("width_specialist_scale must be positive")
        if config.width_state_feature_dim < 1:
            raise ValueError("width_state_feature_dim must be positive")
        if config.width_state_hidden_dim < 1:
            raise ValueError("width_state_hidden_dim must be positive")
        if config.cnn_pool_size < 1:
            raise ValueError("cnn_pool_size must be positive")
        if not config.width_specialist_windows:
            raise ValueError("width_specialist_windows must not be empty")
        if tuple(sorted(set(config.width_specialist_windows))) != tuple(
            config.width_specialist_windows
        ):
            raise ValueError(
                "width_specialist_windows must be unique and strictly increasing"
            )
        if min(config.width_specialist_windows) < 3:
            raise ValueError("width_specialist_windows values must be at least 3")
        if max(config.width_specialist_windows) > config.cnn_window:
            raise ValueError(
                "width_specialist_windows values must not exceed cnn_window"
            )
        if config.width_specialist_multiscale_fusion not in {"concat", "residual"}:
            raise ValueError(
                "width_specialist_multiscale_fusion must be 'concat' or 'residual'"
            )
        if (
            config.width_specialist_multiscale_fusion == "residual"
            and not config.width_specialist_multiscale
        ):
            raise ValueError(
                "residual width fusion requires width_specialist_multiscale"
            )
        if (
            config.width_specialist_multiscale_fusion == "residual"
            and config.cnn_window not in config.width_specialist_windows
        ):
            raise ValueError(
                "residual width fusion requires the full CNN window"
            )

        self.channels = channels
        self.multiscale = config.width_specialist_multiscale
        self.windows = tuple(config.width_specialist_windows)
        self.long_window = config.cnn_window
        self.multiscale_fusion = config.width_specialist_multiscale_fusion
        self.recent_windows = tuple(
            window for window in self.windows if window != config.cnn_window
        )
        self.temporal_branches = nn.ModuleDict()
        temporal_output_dims: dict[int, int] = {}
        if self.multiscale:
            branch_channels = 8
            temporal_dim = 0
            for window in self.windows:
                branch_layers: list[nn.Module] = [
                    nn.Conv1d(
                        len(channels),
                        branch_channels,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.ReLU(),
                ]
                output_steps = window
                if window == config.cnn_window:
                    if config.cnn_pool_size > window:
                        raise ValueError(
                            "cnn_pool_size exceeds the long width-specialist window"
                        )
                    branch_layers.append(
                        nn.MaxPool1d(
                            kernel_size=config.cnn_pool_size,
                            stride=config.cnn_pool_size,
                        )
                    )
                    output_steps = (
                        (window - config.cnn_pool_size) // config.cnn_pool_size + 1
                    )
                branch_layers.append(nn.Flatten())
                self.temporal_branches[str(window)] = nn.Sequential(*branch_layers)
                branch_output_dim = branch_channels * output_steps
                temporal_output_dims[window] = branch_output_dim
                temporal_dim += branch_output_dim
            summary_dim = len(channels) * (1 + 3 * len(self.windows))
            self.temporal = None
        else:
            conv_channels = 16
            convolution_steps = (
                config.cnn_window
                + 2 * (config.cnn_kernel_size // 2)
                - config.cnn_kernel_size
                + 1
            )
            pooled_steps = (
                (convolution_steps - config.cnn_pool_size)
                // config.cnn_pool_size
                + 1
            )
            if pooled_steps < 1:
                raise ValueError("cnn_pool_size exceeds the width-specialist window")
            temporal_dim = conv_channels * pooled_steps
            summary_dim = len(channels) * 4
            self.temporal = nn.Sequential(
                nn.Conv1d(
                    len(channels),
                    conv_channels,
                    kernel_size=config.cnn_kernel_size,
                    padding=config.cnn_kernel_size // 2,
                ),
                nn.ReLU(),
                nn.MaxPool1d(
                    kernel_size=config.cnn_pool_size,
                    stride=config.cnn_pool_size,
                ),
                nn.Flatten(),
            )
        self.state_encoder = (
            nn.Sequential(
                nn.Linear(
                    config.width_state_feature_dim,
                    config.width_state_hidden_dim,
                ),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )
            if config.width_state_features
            else None
        )
        state_dim = config.width_state_hidden_dim if self.state_encoder else 0
        self.scale_projections = nn.ModuleDict()
        self.latest_projection: nn.Sequential | None = None
        self.base_head: nn.Sequential | None = None
        self.recent_residual_head: nn.Sequential | None = None
        self.regressor: nn.Sequential | None = None

        def build_scalar_head(input_dim: int, output_bias: float) -> nn.Sequential:
            head = nn.Sequential(
                nn.Linear(input_dim, config.width_specialist_hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.width_specialist_hidden_dim, 1),
            )
            output_layer = head[-1]
            if isinstance(output_layer, nn.Linear):
                nn.init.zeros_(output_layer.weight)
                nn.init.constant_(output_layer.bias, output_bias)
            return head

        if self.multiscale and self.multiscale_fusion == "residual":
            projection_dim = 8
            summary_per_window_dim = len(channels) * 3
            for window in self.windows:
                self.scale_projections[str(window)] = nn.Sequential(
                    nn.Linear(
                        temporal_output_dims[window] + summary_per_window_dim,
                        projection_dim,
                    ),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                )
            self.latest_projection = nn.Sequential(
                nn.Linear(len(channels), projection_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )
            self.base_head = build_scalar_head(projection_dim, 0.3)
            recent_input_dim = projection_dim * (1 + len(self.recent_windows))
            self.recent_residual_head = build_scalar_head(
                recent_input_dim + state_dim,
                0.0,
            )
        else:
            self.regressor = build_scalar_head(
                temporal_dim + summary_dim + state_dim,
                0.3,
            )
        self.scale = config.width_specialist_scale
        self.width_state_feature_dim = config.width_state_feature_dim

    def forward(
        self,
        cnn_x: Tensor,
        width_state_x: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        selected = cnn_x[:, self.channels, :]
        state_embedding: Tensor | None = None
        if self.state_encoder is not None:
            if width_state_x is None:
                raise ValueError(
                    "width_state_x is required when width_state_features is enabled"
                )
            if (
                width_state_x.ndim != 2
                or width_state_x.shape[1] != self.width_state_feature_dim
            ):
                raise ValueError(
                    "width_state_x must have shape "
                    f"(batch, {self.width_state_feature_dim})"
                )
            state_embedding = self.state_encoder(width_state_x)

        components: dict[str, Tensor] = {}
        if self.multiscale:
            temporal_parts: list[Tensor] = []
            summary_parts = [selected[:, :, -1]]
            scale_embeddings: dict[int, Tensor] = {}
            for window in self.windows:
                recent = selected[:, :, -window:]
                temporal = self.temporal_branches[str(window)](recent)
                statistics = [
                    recent.mean(dim=-1),
                    recent.amax(dim=-1),
                    recent.std(dim=-1, unbiased=False),
                ]
                if self.multiscale_fusion == "residual":
                    scale_embeddings[window] = self.scale_projections[str(window)](
                        torch.cat([temporal, *statistics], dim=1)
                    )
                else:
                    temporal_parts.append(temporal)
                    summary_parts.extend(statistics)
            if self.multiscale_fusion == "residual":
                if (
                    self.latest_projection is None
                    or self.base_head is None
                    or self.recent_residual_head is None
                ):
                    raise RuntimeError("residual width fusion modules are missing")
                base_raw = self.base_head(
                    scale_embeddings[self.long_window]
                ).squeeze(-1)
                recent_parts = [self.latest_projection(selected[:, :, -1])]
                recent_parts.extend(
                    scale_embeddings[window] for window in self.recent_windows
                )
                if state_embedding is not None:
                    recent_parts.append(state_embedding)
                recent_residual = self.recent_residual_head(
                    torch.cat(recent_parts, dim=1)
                ).squeeze(-1)
                raw_half_range = base_raw + recent_residual
                components = {
                    "width_specialist_base_raw_half_range": base_raw,
                    "width_specialist_recent_raw_residual": recent_residual,
                }
            else:
                regression_inputs = [
                    torch.cat(temporal_parts, dim=1),
                    torch.cat(summary_parts, dim=1),
                ]
                if state_embedding is not None:
                    regression_inputs.append(state_embedding)
                if self.regressor is None:
                    raise RuntimeError("multiscale width regressor is missing")
                raw_half_range = self.regressor(
                    torch.cat(regression_inputs, dim=1)
                ).squeeze(-1)
        else:
            if self.temporal is None:
                raise RuntimeError("single-scale width temporal encoder is missing")
            temporal = self.temporal(selected)
            summary = torch.cat(
                [
                    selected[:, :, -1],
                    selected.mean(dim=-1),
                    selected.amax(dim=-1),
                    selected.std(dim=-1, unbiased=False),
                ],
                dim=1,
            )
            regression_inputs = [temporal, summary]
            if state_embedding is not None:
                regression_inputs.append(state_embedding)
            if self.regressor is None:
                raise RuntimeError("single-scale width regressor is missing")
            raw_half_range = self.regressor(
                torch.cat(regression_inputs, dim=1)
            ).squeeze(-1)
        half_range = self.scale * F.softplus(raw_half_range)
        return half_range, raw_half_range, components


class CopperCenterSpecialist(nn.Module):
    """Predict interval center with a minimal direction-only path."""

    def __init__(self, config: CopperIntervalPredictorConfig) -> None:
        super().__init__()
        channels = config.center_specialist_channels
        if not channels:
            raise ValueError("center_specialist_channels must not be empty")
        if min(channels) < 0 or max(channels) >= config.cnn_in_channels:
            raise ValueError("center_specialist_channels contains an invalid index")
        if config.center_specialist_hidden_channels < 1:
            raise ValueError("center_specialist_hidden_channels must be positive")
        if config.center_specialist_kernel_size < 1:
            raise ValueError("center_specialist_kernel_size must be positive")
        if config.center_specialist_kernel_size % 2 == 0:
            raise ValueError("center_specialist_kernel_size must be odd")
        self.channels = channels
        self.configured_as_paper_shallow = (
            config.center_head_mode == "paper_shallow_cnn"
        )
        if config.center_head_mode == "directional_linear":
            self.regressor: nn.Module = nn.Sequential(
                nn.Flatten(),
                nn.Linear(len(channels) * config.cnn_window, 1),
            )
        elif config.center_head_mode == "directional_cnn":
            padding = config.center_specialist_kernel_size // 2
            self.regressor = nn.Sequential(
                nn.Conv1d(
                    len(channels),
                    config.center_specialist_hidden_channels,
                    kernel_size=config.center_specialist_kernel_size,
                    padding=padding,
                ),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(
                    config.center_specialist_hidden_channels * config.cnn_window,
                    1,
                ),
            )
        elif config.center_head_mode == "paper_shallow_cnn":
            paper_window = 10
            paper_channels = 10
            paper_pool_size = 5
            if tuple(channels) != tuple(range(config.cnn_in_channels)):
                raise ValueError(
                    "paper_shallow_cnn requires all CNN input channels in their "
                    "original order"
                )
            if config.cnn_in_channels != paper_channels:
                raise ValueError("paper_shallow_cnn requires exactly 10 input channels")
            if config.cnn_window < paper_window:
                raise ValueError("paper_shallow_cnn requires at least 10 input steps")
            if config.paper_center_pooling not in {"max", "avg", "max_min"}:
                raise ValueError(
                    "paper_center_pooling must be 'max', 'avg', or 'max_min'"
                )
            if config.paper_center_pooling == "max":
                pooling: nn.Module = nn.MaxPool1d(
                    kernel_size=paper_pool_size,
                    stride=paper_pool_size,
                )
                pooled_features = 20
            elif config.paper_center_pooling == "avg":
                pooling = nn.AvgPool1d(
                    kernel_size=paper_pool_size,
                    stride=paper_pool_size,
                )
                pooled_features = 20
            else:
                pooling = SignedMaxMinPool1d(
                    kernel_size=paper_pool_size,
                    stride=paper_pool_size,
                )
                pooled_features = 40
            self.paper_window = paper_window
            self.regressor = nn.Sequential(
                nn.Conv1d(
                    paper_channels,
                    paper_channels,
                    kernel_size=5,
                    padding=2,
                ),
                nn.Tanh(),
                pooling,
                nn.Dropout(config.dropout),
                nn.Flatten(),
                nn.Linear(pooled_features, 4),
                nn.Tanh(),
                nn.Linear(4, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )
        else:
            raise ValueError(
                "center_head_mode must be 'directional_linear', 'directional_cnn', "
                "or 'paper_shallow_cnn' for CopperCenterSpecialist"
            )
        output_layer = self.regressor[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("center specialist must end with a linear output layer")
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

    def forward(self, cnn_x: Tensor) -> Tensor:
        selected = cnn_x[:, self.channels, :]
        if self.configured_as_paper_shallow:
            selected = selected[:, :, -self.paper_window :]
        return self.regressor(selected).squeeze(-1)


class SignedMaxMinPool1d(nn.Module):
    """Retain positive and negative temporal extremes in each segment."""

    def __init__(self, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.max_pool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride)

    def forward(self, inputs: Tensor) -> Tensor:
        maxima = self.max_pool(inputs)
        minima = -self.max_pool(-inputs)
        return torch.cat([maxima, minima], dim=1)


class GraphConvolution(nn.Module):
    """Simple dense GCN layer for small fixed graphs."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        adjacency_norm = normalize_adjacency(adjacency)
        return self.linear(torch.bmm(adjacency_norm, x))


class GraphAttentionLayer(nn.Module):
    """Dense multi-head GAT layer for small weighted graphs.GAT图注意力层"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int = 4,
        concat: bool = True,
        attention_dropout: float = 0.1,
        negative_slope: float = 0.2,
        use_edge_weights: bool = True,
    ) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError("GAT heads must be at least 1")
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads
        self.concat = concat
        self.use_edge_weights = use_edge_weights

        self.linear = nn.Linear(in_features, heads * out_features, bias=False)
        self.attn_src = nn.Parameter(torch.empty(heads, out_features))
        self.attn_dst = nn.Parameter(torch.empty(heads, out_features))
        bias_dim = heads * out_features if concat else out_features
        self.bias = nn.Parameter(torch.zeros(bias_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, adjacency: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 3:
            raise ValueError(f"graph features must be 3D (batch, nodes, features), got {tuple(x.shape)}")
        if adjacency.ndim != 3:
            raise ValueError(f"adjacency must be 3D (batch, nodes, nodes), got {tuple(adjacency.shape)}")
        if x.shape[1] != adjacency.shape[1] or adjacency.shape[1] != adjacency.shape[2]:
            raise ValueError(
                "graph features and adjacency must agree on node count, "
                f"got x={tuple(x.shape)} adjacency={tuple(adjacency.shape)}"
            )

        batch_size, num_nodes, _ = x.shape
        h = self.linear(x).view(batch_size, num_nodes, self.heads, self.out_features)

        src_scores = torch.sum(h * self.attn_src.view(1, 1, self.heads, self.out_features), dim=-1)
        dst_scores = torch.sum(h * self.attn_dst.view(1, 1, self.heads, self.out_features), dim=-1)
        scores = src_scores.permute(0, 2, 1).unsqueeze(-1) + dst_scores.permute(0, 2, 1).unsqueeze(-2)
        scores = self.leaky_relu(scores)

        edge_mask = adjacency > 0
        if self.use_edge_weights:
            edge_bias = torch.log(adjacency.clamp_min(1e-8)).unsqueeze(1)
            scores = scores + edge_bias
        scores = scores.masked_fill(~edge_mask.unsqueeze(1), torch.finfo(scores.dtype).min)

        attention = torch.softmax(scores, dim=-1)
        attention_for_output = self.attention_dropout(attention)

        h_by_head = h.permute(0, 2, 1, 3)
        out = torch.matmul(attention_for_output, h_by_head)
        if self.concat:
            out = out.permute(0, 2, 1, 3).reshape(batch_size, num_nodes, self.heads * self.out_features)
        else:
            out = out.mean(dim=1)
        return out + self.bias, attention


class GAEBranch(nn.Module):
    """Graph auto-encoder branch for one graph."""

    def __init__(
        self,
        num_nodes: int,
        copper_index: int,
        config: CopperIntervalPredictorConfig,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.copper_index = copper_index
        self.embedding_dim = config.gae_embedding_dim
        self.conv1 = GraphConvolution(config.node_feature_dim, config.gae_hidden_dim)
        self.conv2 = GraphConvolution(config.gae_hidden_dim, config.gae_embedding_dim)
        self.dropout = nn.Dropout(config.dropout)

    def encode(self, x: Tensor, adjacency: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"graph features must be 3D (batch, nodes, features), got {tuple(x.shape)}")
        if adjacency.ndim != 3:
            raise ValueError(f"adjacency must be 3D (batch, nodes, nodes), got {tuple(adjacency.shape)}")
        if x.shape[1] != self.num_nodes:
            raise ValueError(f"expected {self.num_nodes} nodes, got {x.shape[1]}")
        h = F.relu(self.conv1(x, adjacency))
        h = self.dropout(h)
        return self.conv2(h, adjacency)

    @staticmethod
    def decode(z: Tensor) -> Tensor:
        return torch.sigmoid(torch.bmm(z, z.transpose(1, 2)))

    def graph_vector(self, z: Tensor) -> Tensor:
        copper_embedding = z[:, self.copper_index, :]
        graph_mean = z.mean(dim=1)
        return torch.cat([copper_embedding, graph_mean], dim=-1)

    def forward(self, x: Tensor, adjacency: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = self.encode(x, adjacency)
        reconstruction = self.decode(z)
        vector = self.graph_vector(z)
        return vector, z, reconstruction


class GATGAEBranch(nn.Module):
    """Graph auto-encoder branch with a GAT encoder."""

    def __init__(
        self,
        num_nodes: int,
        copper_index: int,
        config: CopperIntervalPredictorConfig,
    ) -> None:
        super().__init__()
        if config.gae_hidden_dim % config.gat_heads != 0:
            raise ValueError("gae_hidden_dim must be divisible by gat_heads for the first GAT layer")
        self.num_nodes = num_nodes
        self.copper_index = copper_index
        self.embedding_dim = config.gae_embedding_dim
        hidden_per_head = config.gae_hidden_dim // config.gat_heads
        self.gat1 = GraphAttentionLayer(
            in_features=config.node_feature_dim,
            out_features=hidden_per_head,
            heads=config.gat_heads,
            concat=True,
            attention_dropout=config.gat_attention_dropout,
            negative_slope=config.gat_negative_slope,
            use_edge_weights=config.gat_use_edge_weights,
        )
        self.gat2 = GraphAttentionLayer(
            in_features=config.gae_hidden_dim,
            out_features=config.gae_embedding_dim,
            heads=config.gat_heads,
            concat=False,
            attention_dropout=config.gat_attention_dropout,
            negative_slope=config.gat_negative_slope,
            use_edge_weights=config.gat_use_edge_weights,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.last_attention_1: Tensor | None = None
        self.last_attention_2: Tensor | None = None

    def encode(self, x: Tensor, adjacency: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"graph features must be 3D (batch, nodes, features), got {tuple(x.shape)}")
        if adjacency.ndim != 3:
            raise ValueError(f"adjacency must be 3D (batch, nodes, nodes), got {tuple(adjacency.shape)}")
        if x.shape[1] != self.num_nodes:
            raise ValueError(f"expected {self.num_nodes} nodes, got {x.shape[1]}")

        h, attention_1 = self.gat1(x, adjacency)
        h = self.dropout(F.elu(h))
        z, attention_2 = self.gat2(h, adjacency)
        self.last_attention_1 = attention_1
        self.last_attention_2 = attention_2
        return z

    @staticmethod
    def decode(z: Tensor) -> Tensor:
        return torch.sigmoid(torch.bmm(z, z.transpose(1, 2)))

    def graph_vector(self, z: Tensor) -> Tensor:
        copper_embedding = z[:, self.copper_index, :]
        graph_mean = z.mean(dim=1)
        return torch.cat([copper_embedding, graph_mean], dim=-1)

    def forward(self, x: Tensor, adjacency: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = self.encode(x, adjacency)
        reconstruction = self.decode(z)
        vector = self.graph_vector(z)
        return vector, z, reconstruction

    def attention_maps(self) -> dict[str, Tensor]:
        if self.last_attention_1 is None or self.last_attention_2 is None:
            return {}
        return {
            "attention_1": self.last_attention_1,
            "attention_2": self.last_attention_2,
        }


class BranchAttentionFusion(nn.Module):
    """Fuse market, demand, and supply graph vectors with CNN-guided attention."""

    def __init__(
        self,
        cnn_dim: int,
        graph_dim: int,
        attention_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query = nn.Linear(cnn_dim, attention_dim)
        self.key = nn.Linear(graph_dim, attention_dim)
        self.value = nn.Linear(graph_dim, graph_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(attention_dim)

    def forward(
        self,
        v1: Tensor,
        v_market: Tensor,
        v_demand: Tensor,
        v_supply: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        graph_vectors = torch.stack([v_market, v_demand, v_supply], dim=1)

        query = self.query(v1).unsqueeze(1)
        keys = self.key(graph_vectors)
        values = self.dropout(self.value(graph_vectors))

        scores = torch.sum(query * keys, dim=-1) / self.scale
        attention = torch.softmax(scores, dim=1)

        v_graph = torch.sum(attention.unsqueeze(-1) * values, dim=1)
        fused = torch.cat([v1, v_graph], dim=-1)
        return fused, attention, v_graph


class CopperIntervalPredictor(nn.Module):
    """CNN + market/demand/supply GAE fusion model."""

    def __init__(self, config: CopperIntervalPredictorConfig | None = None) -> None:
        super().__init__()
        self.config = config or CopperIntervalPredictorConfig()
        if self.config.model_variant not in {"hybrid", "cnn_only"}:
            raise ValueError("model_variant must be 'hybrid' or 'cnn_only'")
        if self.config.center_head_mode not in {
            "fusion_mlp",
            "directional_linear",
            "directional_cnn",
            "paper_shallow_cnn",
        }:
            raise ValueError(
                "center_head_mode must be 'fusion_mlp', 'directional_linear', "
                "'directional_cnn', or 'paper_shallow_cnn'"
            )
        if self.config.graph_encoder not in {"gcn", "gat"}:
            raise ValueError("graph_encoder must be 'gcn' or 'gat'")
        if self.config.fusion_mode not in {"concat", "branch_attention"}:
            raise ValueError("fusion_mode must be 'concat' or 'branch_attention'")
        if self.config.prediction_mode not in {"bounds", "center_half", "clusterwise"}:
            raise ValueError(
                "prediction_mode must be 'bounds', 'center_half', or 'clusterwise'"
            )
        if self.config.width_specialist and self.config.prediction_mode != "bounds":
            raise ValueError("width_specialist requires prediction_mode='bounds'")
        if self.config.center_head_mode != "fusion_mlp" and (
            self.config.model_variant != "cnn_only"
            or self.config.prediction_mode != "bounds"
            or not self.config.width_specialist
        ):
            raise ValueError(
                "directional center specialists require model_variant='cnn_only', "
                "prediction_mode='bounds', and width_specialist=True"
            )
        if (
            self.config.width_specialist_multiscale
            and not self.config.width_specialist
        ):
            raise ValueError(
                "width_specialist_multiscale requires width_specialist"
            )
        if (
            self.config.width_specialist_multiscale_fusion == "residual"
            and not self.config.width_specialist_multiscale
        ):
            raise ValueError(
                "residual width fusion requires width_specialist_multiscale"
            )
        if self.config.width_state_features and not self.config.width_specialist:
            raise ValueError("width_state_features requires width_specialist")
        if self.config.clusterwise_num_clusters < 2:
            raise ValueError("clusterwise_num_clusters must be at least 2")
        if self.config.clusterwise_half_range_epsilon <= 0:
            raise ValueError("clusterwise_half_range_epsilon must be positive")
        if self.config.clusterwise_gate and self.config.prediction_mode != "clusterwise":
            raise ValueError("clusterwise_gate requires prediction_mode='clusterwise'")
        if self.config.volatility_conditioning and not self.config.volatility_auxiliary:
            raise ValueError(
                "volatility_conditioning requires volatility_auxiliary"
            )
        self.cnn = (
            CopperCNN1D(self.config)
            if self.config.center_head_mode == "fusion_mlp"
            or self.config.model_variant != "cnn_only"
            else None
        )
        self.branch_attention: BranchAttentionFusion | None = None
        self.market_gae: GAEBranch | GATGAEBranch | None = None
        self.demand_gae: GAEBranch | GATGAEBranch | None = None
        self.supply_gae: GAEBranch | GATGAEBranch | None = None
        if self.config.model_variant == "cnn_only":
            fusion_dim = self.config.cnn_output_dim
        else:
            graph_specs = default_graph_specs()
            graph_branch = GAEBranch if self.config.graph_encoder == "gcn" else GATGAEBranch
            self.market_gae = graph_branch(
                graph_specs["market"].num_nodes,
                graph_specs["market"].copper_index,
                self.config,
            )
            self.demand_gae = graph_branch(
                graph_specs["demand"].num_nodes,
                graph_specs["demand"].copper_index,
                self.config,
            )
            self.supply_gae = graph_branch(
                graph_specs["supply"].num_nodes,
                graph_specs["supply"].copper_index,
                self.config,
            )

            gae_vector_dim = self.config.gae_embedding_dim * 2
            if self.config.fusion_mode == "branch_attention":
                self.branch_attention = BranchAttentionFusion(
                    cnn_dim=self.config.cnn_output_dim,
                    graph_dim=gae_vector_dim,
                    attention_dim=self.config.branch_attention_dim,
                    dropout=self.config.dropout,
                )
                fusion_dim = self.config.cnn_output_dim + gae_vector_dim
            else:
                fusion_dim = self.config.cnn_output_dim + gae_vector_dim * 3

        self.volatility_head = (
            nn.Linear(fusion_dim, 1) if self.config.volatility_auxiliary else None
        )
        self.volatility_width_scale = (
            nn.Parameter(torch.tensor(-4.6))
            if self.config.volatility_conditioning
            else None
        )
        self.width_specialist = (
            CopperWidthSpecialist(self.config)
            if self.config.width_specialist
            else None
        )
        self.center_specialist = (
            CopperCenterSpecialist(self.config)
            if self.config.center_head_mode != "fusion_mlp"
            else None
        )

        def build_head(output_dim: int = 2) -> nn.Sequential:
            mlp_layers: list[nn.Module] = []
            in_dim = fusion_dim
            for hidden_dim in self.config.mlp_hidden_dims:
                mlp_layers.extend(
                    [
                        nn.Linear(in_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(self.config.dropout),
                    ]
                )
                in_dim = hidden_dim
            mlp_layers.append(nn.Linear(in_dim, output_dim))
            return nn.Sequential(*mlp_layers)

        if self.config.prediction_mode in {"bounds", "center_half"}:
            head_output_dim = 1 if self.config.width_specialist else 2
            self.head: nn.Sequential | None = (
                None
                if self.center_specialist is not None
                else build_head(head_output_dim)
            )
            self.clusterwise_heads: nn.ModuleList | None = None
            self.clusterwise_gate: nn.Linear | None = None
            if self.config.prediction_mode == "center_half":
                output_layer = self.head[-1]
                if isinstance(output_layer, nn.Linear):
                    nn.init.zeros_(output_layer.bias)
                    output_layer.bias.data[1] = -4.0
        else:
            self.head = None
            self.clusterwise_heads = nn.ModuleList(
                build_head() for _ in range(self.config.clusterwise_num_clusters)
            )
            self.clusterwise_gate = (
                nn.Linear(fusion_dim, self.config.clusterwise_num_clusters)
                if self.config.clusterwise_gate
                else None
            )
            for clusterwise_head in self.clusterwise_heads:
                output_layer = clusterwise_head[-1]
                if isinstance(output_layer, nn.Linear):
                    nn.init.zeros_(output_layer.bias)
                    output_layer.bias.data[1] = -4.0

    def forward(
        self,
        cnn_x: Tensor,
        market_x: Tensor | None = None,
        market_adj: Tensor | None = None,
        demand_x: Tensor | None = None,
        demand_adj: Tensor | None = None,
        supply_x: Tensor | None = None,
        supply_adj: Tensor | None = None,
        width_state_x: Tensor | None = None,
        cluster_id: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        def condition_prediction(
            prediction: Tensor, volatility_logit: Tensor | None
        ) -> tuple[Tensor, Tensor | None]:
            if self.volatility_width_scale is None or volatility_logit is None:
                return prediction, None
            signed_score = torch.sigmoid(volatility_logit) - 0.5
            width_adjustment = signed_score * F.softplus(
                self.volatility_width_scale
            )
            adjustment = torch.stack(
                [-0.5 * width_adjustment, 0.5 * width_adjustment], dim=1
            )
            return prediction + adjustment, width_adjustment

        def predict_fused(fused: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
            if self.config.prediction_mode == "bounds":
                if self.head is None and self.center_specialist is None:
                    raise RuntimeError("direct interval head is not initialized")
                if self.width_specialist is not None:
                    centers = (
                        self.center_specialist(cnn_x)
                        if self.center_specialist is not None
                        else self.head(fused).squeeze(-1)
                    )
                    half_ranges, raw_half_ranges, width_specialist_components = (
                        self.width_specialist(
                            cnn_x,
                            width_state_x,
                        )
                    )
                    half_ranges = (
                        half_ranges + self.config.clusterwise_half_range_epsilon
                    )
                    prediction = torch.stack(
                        [centers - half_ranges, centers + half_ranges], dim=1
                    )
                    return prediction, {
                        "global_center": centers,
                        "global_half_range": half_ranges,
                        "width_specialist_raw_half_range": raw_half_ranges,
                        **width_specialist_components,
                    }
                return self.head(fused), {}
            if self.config.prediction_mode == "center_half":
                if self.head is None:
                    raise RuntimeError("center/half-range head is not initialized")
                raw_prediction = self.head(fused)
                centers = raw_prediction[:, 0]
                half_ranges = F.softplus(raw_prediction[:, 1])
                half_ranges = half_ranges + self.config.clusterwise_half_range_epsilon
                prediction = torch.stack(
                    [centers - half_ranges, centers + half_ranges], dim=1
                )
                return prediction, {
                    "global_center": centers,
                    "global_half_range": half_ranges,
                }
            if self.clusterwise_heads is None:
                raise RuntimeError("clusterwise heads are not initialized")
            raw_candidates = torch.stack(
                [head(fused) for head in self.clusterwise_heads], dim=1
            )
            centers = raw_candidates[:, :, 0]
            half_ranges = F.softplus(raw_candidates[:, :, 1])
            half_ranges = half_ranges + self.config.clusterwise_half_range_epsilon
            candidate_bounds = torch.stack(
                [centers - half_ranges, centers + half_ranges], dim=-1
            )
            selected_clusters = cluster_id
            if selected_clusters is None:
                selected_clusters = torch.zeros(
                    fused.shape[0], dtype=torch.long, device=fused.device
                )
            else:
                selected_clusters = selected_clusters.to(fused.device, dtype=torch.long)
            if selected_clusters.ndim != 1 or selected_clusters.shape[0] != fused.shape[0]:
                raise ValueError("cluster_id must have shape (batch,)")
            if torch.any(selected_clusters < 0) or torch.any(
                selected_clusters >= self.config.clusterwise_num_clusters
            ):
                raise ValueError("cluster_id contains an invalid cluster index")
            batch_indices = torch.arange(fused.shape[0], device=fused.device)
            prediction = candidate_bounds[batch_indices, selected_clusters]
            clusterwise_aux = {
                "clusterwise_embedding": fused,
                "clusterwise_candidate_centers": centers,
                "clusterwise_candidate_half_ranges": half_ranges,
                "clusterwise_candidate_bounds": candidate_bounds,
                "clusterwise_selected_cluster": selected_clusters,
            }
            if self.clusterwise_gate is not None:
                clusterwise_aux["clusterwise_gate_logits"] = self.clusterwise_gate(fused)
                if cluster_id is not None:
                    clusterwise_aux["clusterwise_gate_target"] = selected_clusters
            return prediction, clusterwise_aux

        v1 = (
            self.cnn(cnn_x)
            if self.cnn is not None
            else cnn_x.new_zeros((cnn_x.shape[0], self.config.cnn_output_dim))
        )
        if self.config.model_variant == "cnn_only":
            prediction, prediction_aux = predict_fused(v1)
            volatility_logit = (
                self.volatility_head(v1).squeeze(-1)
                if self.volatility_head is not None
                else None
            )
            prediction, width_adjustment = condition_prediction(
                prediction, volatility_logit
            )
            if return_aux:
                aux = {
                    "v1_cnn": v1,
                    "fused_embedding": v1,
                    **prediction_aux,
                }
                if volatility_logit is not None:
                    aux["volatility_logit"] = volatility_logit
                if width_adjustment is not None:
                    aux["volatility_width_adjustment"] = width_adjustment
                return prediction, aux
            return prediction

        if self.market_gae is None or self.demand_gae is None or self.supply_gae is None:
            raise RuntimeError("hybrid model graph branches are not initialized")
        if any(
            value is None
            for value in (
                market_x,
                market_adj,
                demand_x,
                demand_adj,
                supply_x,
                supply_adj,
            )
        ):
            raise ValueError("hybrid model requires all graph inputs")
        v2, z_market, a_market_hat = self.market_gae(market_x, market_adj)
        v3, z_demand, a_demand_hat = self.demand_gae(demand_x, demand_adj)
        v4, z_supply, a_supply_hat = self.supply_gae(supply_x, supply_adj)

        aux_extra: dict[str, Tensor] = {}
        if self.config.fusion_mode == "branch_attention":
            if self.branch_attention is None:
                raise RuntimeError("branch attention module is not initialized")
            fused, branch_attention, v_graph = self.branch_attention(v1, v2, v3, v4)
            aux_extra["branch_attention"] = branch_attention
            aux_extra["v_graph_attention"] = v_graph
        else:
            fused = torch.cat([v1, v2, v3, v4], dim=-1)

        prediction, prediction_aux = predict_fused(fused)
        volatility_logit = (
            self.volatility_head(fused).squeeze(-1)
            if self.volatility_head is not None
            else None
        )
        prediction, width_adjustment = condition_prediction(
            prediction, volatility_logit
        )

        if not return_aux:
            return prediction
        aux = {
            "v1_cnn": v1,
            "fused_embedding": fused,
            "v2_market": v2,
            "v3_demand": v3,
            "v4_supply": v4,
            "z_market": z_market,
            "z_demand": z_demand,
            "z_supply": z_supply,
            "a_market_hat": a_market_hat,
            "a_demand_hat": a_demand_hat,
            "a_supply_hat": a_supply_hat,
            **prediction_aux,
        }
        if volatility_logit is not None:
            aux["volatility_logit"] = volatility_logit
        if width_adjustment is not None:
            aux["volatility_width_adjustment"] = width_adjustment
        if self.config.graph_encoder == "gat":
            for prefix, branch in (
                ("market", self.market_gae),
                ("demand", self.demand_gae),
                ("supply", self.supply_gae),
            ):
                if isinstance(branch, GATGAEBranch):
                    for name, attention in branch.attention_maps().items():
                        aux[f"{prefix}_gat_{name}"] = attention.detach()
        aux.update(aux_extra)
        return prediction, aux


def interval_prediction_loss_components(
    prediction: Tensor,
    target: Tensor,
    bound_penalty_weight: float = 1.0,
    width_loss_weight: float = 0.0,
    width_dynamics_loss_weight: float = 0.0,
    width_dynamics_epsilon: float = 1e-8,
    high_volatility_weight: float = 0.0,
    high_volatility_threshold: float | None = None,
) -> dict[str, Tensor]:
    """Return the supervised interval-loss components separately."""

    squared_error_per_sample = (prediction - target).pow(2).mean(dim=1)
    mse = F.mse_loss(prediction, target)
    target_width = target[:, 1] - target[:, 0]
    if high_volatility_threshold is not None:
        high_volatility_mask = target_width >= high_volatility_threshold
    else:
        if high_volatility_weight > 0:
            raise ValueError(
                "high_volatility_threshold is required when high_volatility_weight > 0"
            )
        high_volatility_mask = torch.zeros_like(target_width, dtype=torch.bool)
    sample_weight = 1.0 + high_volatility_weight * high_volatility_mask.to(
        prediction.dtype
    )
    sample_weight_sum = sample_weight.sum().clamp_min(1.0)
    low = prediction[:, 0]
    high = prediction[:, 1]
    predicted_width = high - low
    width_loss = F.mse_loss(predicted_width, target_width)
    predicted_width_centered = predicted_width - predicted_width.mean()
    target_width_centered = target_width - target_width.mean()
    target_width_scale = (
        target_width_centered.pow(2).mean().detach().clamp_min(width_dynamics_epsilon)
    )
    width_dynamics_loss = (
        F.mse_loss(predicted_width_centered, target_width_centered)
        / target_width_scale
    )
    bound_penalty_per_sample = F.relu(low - high).pow(2)
    if high_volatility_weight == 0:
        volatility_weighted_mse = mse
        bound_penalty = bound_penalty_per_sample.mean()
    else:
        volatility_weighted_mse = (
            squared_error_per_sample * sample_weight
        ).sum() / sample_weight_sum
        bound_penalty = (
            bound_penalty_per_sample * sample_weight
        ).sum() / sample_weight_sum
    weighted_width_loss = width_loss_weight * width_loss
    weighted_width_dynamics_loss = width_dynamics_loss_weight * width_dynamics_loss
    supervised = (
        volatility_weighted_mse
        + bound_penalty_weight * bound_penalty
        + weighted_width_loss
        + weighted_width_dynamics_loss
    )
    return {
        "mse_loss": mse,
        "volatility_weighted_mse_loss": volatility_weighted_mse,
        "width_loss": width_loss,
        "weighted_width_loss": weighted_width_loss,
        "width_dynamics_loss": width_dynamics_loss,
        "weighted_width_dynamics_loss": weighted_width_dynamics_loss,
        "bound_penalty_loss": bound_penalty,
        "mean_sample_weight": sample_weight.mean(),
        "high_volatility_fraction": high_volatility_mask.to(
            prediction.dtype
        ).mean(),
        "supervised_loss": supervised,
    }


def interval_prediction_loss(
    prediction: Tensor,
    target: Tensor,
    bound_weight: float = 1.0,
) -> Tensor:
    """MSE loss plus a penalty when predicted low is above predicted high."""

    return interval_prediction_loss_components(
        prediction,
        target,
        bound_penalty_weight=bound_weight,
    )["supervised_loss"]


def gae_reconstruction_loss(reconstruction: Tensor, adjacency: Tensor) -> Tensor:
    """Reconstruction loss for one GAE branch."""

    return F.mse_loss(reconstruction, adjacency.clamp(0.0, 1.0))


def centered_dynamics_loss(
    prediction: Tensor,
    target: Tensor,
    epsilon: float = 1e-8,
) -> Tensor:
    """Match target-relative dynamics while remaining invariant to batch means."""

    prediction_centered = prediction - prediction.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)
    target_scale = target_centered.pow(2).mean().detach().clamp_min(epsilon)
    return F.mse_loss(prediction_centered, target_centered) / target_scale


def training_loss_components(
    prediction: Tensor,
    target: Tensor,
    aux: dict[str, Tensor],
    market_adj: Tensor | None,
    demand_adj: Tensor | None,
    supply_adj: Tensor | None,
    supervised_weight: float = 1.0,
    bound_penalty_weight: float = 1.0,
    reconstruction_weight: float = 5e-4,
    anti_collapse_weight: float = 0.0,
    anti_collapse_epsilon: float = 1e-8,
    width_loss_weight: float = 0.0,
    width_dynamics_loss_weight: float = 0.0,
    width_dynamics_epsilon: float = 1e-8,
    volatility_auxiliary_weight: float = 0.0,
    volatility_auxiliary_positive_weight: float = 1.0,
    high_volatility_weight: float = 0.0,
    high_volatility_threshold: float | None = None,
    clusterwise_center_weight: float = 1.0,
    clusterwise_half_range_weight: float = 1.0,
    clusterwise_gate_weight: float = 0.0,
) -> dict[str, Tensor]:
    """Return weighted total loss and every raw component used to build it."""

    interval = interval_prediction_loss_components(
        prediction,
        target,
        bound_penalty_weight=bound_penalty_weight,
        width_loss_weight=width_loss_weight,
        width_dynamics_loss_weight=width_dynamics_loss_weight,
        width_dynamics_epsilon=width_dynamics_epsilon,
        high_volatility_weight=high_volatility_weight,
        high_volatility_threshold=high_volatility_threshold,
    )
    if {"global_center", "global_half_range"}.issubset(aux):
        target_centers = target.mean(dim=1)
        target_half_ranges = 0.5 * (target[:, 1] - target[:, 0])
        clusterwise_center_loss = F.mse_loss(
            aux["global_center"], target_centers
        )
        clusterwise_half_range_loss = F.mse_loss(
            aux["global_half_range"], target_half_ranges
        )
        clusterwise_objective = (
            clusterwise_center_weight * clusterwise_center_loss
            + clusterwise_half_range_weight * clusterwise_half_range_loss
        )
        interval = {**interval, "supervised_loss": clusterwise_objective}
    elif {
        "clusterwise_candidate_centers",
        "clusterwise_candidate_half_ranges",
        "clusterwise_selected_cluster",
    }.issubset(aux):
        cluster_ids = aux["clusterwise_selected_cluster"].long()
        batch_indices = torch.arange(target.shape[0], device=target.device)
        selected_centers = aux["clusterwise_candidate_centers"][
            batch_indices, cluster_ids
        ]
        selected_half_ranges = aux["clusterwise_candidate_half_ranges"][
            batch_indices, cluster_ids
        ]
        target_centers = target.mean(dim=1)
        target_half_ranges = 0.5 * (target[:, 1] - target[:, 0])
        clusterwise_center_loss = F.mse_loss(selected_centers, target_centers)
        clusterwise_half_range_loss = F.mse_loss(
            selected_half_ranges, target_half_ranges
        )
        clusterwise_objective = (
            clusterwise_center_weight * clusterwise_center_loss
            + clusterwise_half_range_weight * clusterwise_half_range_loss
        )
        interval = {**interval, "supervised_loss": clusterwise_objective}
    else:
        clusterwise_center_loss = prediction.new_zeros(())
        clusterwise_half_range_loss = prediction.new_zeros(())
        clusterwise_objective = prediction.new_zeros(())
    if {
        "a_market_hat",
        "a_demand_hat",
        "a_supply_hat",
    }.issubset(aux):
        if market_adj is None or demand_adj is None or supply_adj is None:
            raise ValueError("graph reconstruction outputs require graph adjacencies")
        market_reconstruction = gae_reconstruction_loss(aux["a_market_hat"], market_adj)
        demand_reconstruction = gae_reconstruction_loss(aux["a_demand_hat"], demand_adj)
        supply_reconstruction = gae_reconstruction_loss(aux["a_supply_hat"], supply_adj)
        reconstruction = (
            market_reconstruction
            + demand_reconstruction
            + supply_reconstruction
        ) / 3.0
    else:
        market_reconstruction = prediction.new_zeros(())
        demand_reconstruction = prediction.new_zeros(())
        supply_reconstruction = prediction.new_zeros(())
        reconstruction = prediction.new_zeros(())
    anti_collapse = centered_dynamics_loss(
        prediction,
        target,
        epsilon=anti_collapse_epsilon,
    )
    weighted_supervised = supervised_weight * interval["supervised_loss"]
    weighted_reconstruction = reconstruction_weight * reconstruction
    weighted_anti_collapse = anti_collapse_weight * anti_collapse
    if "volatility_logit" in aux:
        if high_volatility_threshold is None:
            raise ValueError(
                "high_volatility_threshold is required for volatility auxiliary loss"
            )
        target_width = target[:, 1] - target[:, 0]
        volatility_target = (target_width >= high_volatility_threshold).to(
            prediction.dtype
        )
        volatility_auxiliary = F.binary_cross_entropy_with_logits(
            aux["volatility_logit"],
            volatility_target,
            pos_weight=prediction.new_tensor(volatility_auxiliary_positive_weight),
        )
        volatility_auxiliary_positive_rate = (
            aux["volatility_logit"] >= 0
        ).to(prediction.dtype).mean()
        volatility_auxiliary_accuracy = (
            (aux["volatility_logit"] >= 0) == volatility_target.bool()
        ).to(prediction.dtype).mean()
    else:
        if volatility_auxiliary_weight > 0:
            raise ValueError(
                "model must enable volatility_auxiliary when its loss weight is positive"
            )
        volatility_auxiliary = prediction.new_zeros(())
        volatility_auxiliary_accuracy = prediction.new_zeros(())
        volatility_auxiliary_positive_rate = prediction.new_zeros(())
    weighted_volatility_auxiliary = (
        volatility_auxiliary_weight * volatility_auxiliary
    )
    if {
        "clusterwise_gate_logits",
        "clusterwise_gate_target",
    }.issubset(aux):
        clusterwise_gate_loss = F.cross_entropy(
            aux["clusterwise_gate_logits"],
            aux["clusterwise_gate_target"].long(),
        )
        clusterwise_gate_accuracy = (
            aux["clusterwise_gate_logits"].argmax(dim=1)
            == aux["clusterwise_gate_target"].long()
        ).to(prediction.dtype).mean()
    else:
        clusterwise_gate_loss = prediction.new_zeros(())
        clusterwise_gate_accuracy = prediction.new_zeros(())
    weighted_clusterwise_gate = clusterwise_gate_weight * clusterwise_gate_loss
    total = (
        weighted_supervised
        + weighted_reconstruction
        + weighted_anti_collapse
        + weighted_volatility_auxiliary
        + weighted_clusterwise_gate
    )
    return {
        "total_loss": total,
        **interval,
        "market_reconstruction_loss": market_reconstruction,
        "demand_reconstruction_loss": demand_reconstruction,
        "supply_reconstruction_loss": supply_reconstruction,
        "reconstruction_loss": reconstruction,
        "anti_collapse_loss": anti_collapse,
        "weighted_supervised_loss": weighted_supervised,
        "weighted_reconstruction_loss": weighted_reconstruction,
        "weighted_anti_collapse_loss": weighted_anti_collapse,
        "volatility_auxiliary_loss": volatility_auxiliary,
        "weighted_volatility_auxiliary_loss": weighted_volatility_auxiliary,
        "volatility_auxiliary_accuracy": volatility_auxiliary_accuracy,
        "volatility_auxiliary_positive_rate": volatility_auxiliary_positive_rate,
        "clusterwise_center_loss": clusterwise_center_loss,
        "clusterwise_half_range_loss": clusterwise_half_range_loss,
        "clusterwise_objective": clusterwise_objective,
        "clusterwise_gate_loss": clusterwise_gate_loss,
        "weighted_clusterwise_gate_loss": weighted_clusterwise_gate,
        "clusterwise_gate_accuracy": clusterwise_gate_accuracy,
    }


def total_training_loss(
    prediction: Tensor,
    target: Tensor,
    aux: dict[str, Tensor],
    market_adj: Tensor | None,
    demand_adj: Tensor | None,
    supply_adj: Tensor | None,
    interval_weight: float | None = None,
    reconstruction_weight: float = 5e-4,
    supervised_weight: float = 1.0,
    bound_penalty_weight: float = 1.0,
    anti_collapse_weight: float = 0.0,
    anti_collapse_epsilon: float = 1e-8,
    width_loss_weight: float = 0.0,
    width_dynamics_loss_weight: float = 0.0,
    width_dynamics_epsilon: float = 1e-8,
    volatility_auxiliary_weight: float = 0.0,
    volatility_auxiliary_positive_weight: float = 1.0,
    high_volatility_weight: float = 0.0,
    high_volatility_threshold: float | None = None,
    clusterwise_center_weight: float = 1.0,
    clusterwise_half_range_weight: float = 1.0,
    clusterwise_gate_weight: float = 0.0,
) -> Tensor:
    """Return the combined supervised and graph-reconstruction loss.

    ``interval_weight`` is retained as a backward-compatible alias for the old
    bound-penalty weight. New code should use ``bound_penalty_weight`` so the
    role of each weight is explicit.
    """

    if interval_weight is not None:
        bound_penalty_weight = interval_weight
    return training_loss_components(
        prediction=prediction,
        target=target,
        aux=aux,
        market_adj=market_adj,
        demand_adj=demand_adj,
        supply_adj=supply_adj,
        supervised_weight=supervised_weight,
        bound_penalty_weight=bound_penalty_weight,
        reconstruction_weight=reconstruction_weight,
        anti_collapse_weight=anti_collapse_weight,
        anti_collapse_epsilon=anti_collapse_epsilon,
        width_loss_weight=width_loss_weight,
        width_dynamics_loss_weight=width_dynamics_loss_weight,
        width_dynamics_epsilon=width_dynamics_epsilon,
        volatility_auxiliary_weight=volatility_auxiliary_weight,
        volatility_auxiliary_positive_weight=volatility_auxiliary_positive_weight,
        high_volatility_weight=high_volatility_weight,
        high_volatility_threshold=high_volatility_threshold,
        clusterwise_center_weight=clusterwise_center_weight,
        clusterwise_half_range_weight=clusterwise_half_range_weight,
        clusterwise_gate_weight=clusterwise_gate_weight,
    )["total_loss"]
