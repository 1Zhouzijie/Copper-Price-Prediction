"""Independent CNN-GCN experts with soft residual routing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from .model import CopperIntervalPredictor, CopperIntervalPredictorConfig


@dataclass(frozen=True)
class SoftResidualExpertsConfig:
    """Hyperparameters for the stage-two residual expert model."""

    num_experts: int = 2
    gate_hidden_dim: int = 64
    gate_temperature: float = 1.0
    center_residual_limit: float = 0.02
    half_range_log_limit: float = 0.7
    half_range_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_experts < 2:
            raise ValueError("num_experts must be at least 2")
        if self.gate_hidden_dim < 1:
            raise ValueError("gate_hidden_dim must be positive")
        if self.gate_temperature <= 0:
            raise ValueError("gate_temperature must be positive")
        if self.center_residual_limit <= 0:
            raise ValueError("center_residual_limit must be positive")
        if self.half_range_log_limit <= 0:
            raise ValueError("half_range_log_limit must be positive")
        if self.half_range_epsilon <= 0:
            raise ValueError("half_range_epsilon must be positive")


def predictor_config_from_mapping(
    config_data: Mapping[str, Any],
) -> CopperIntervalPredictorConfig:
    """Restore a predictor config saved in JSON or a torch checkpoint."""

    normalized = dict(config_data)
    for tuple_key in (
        "cnn_channels",
        "mlp_hidden_dims",
        "width_specialist_channels",
    ):
        if tuple_key in normalized:
            normalized[tuple_key] = tuple(normalized[tuple_key])
    return CopperIntervalPredictorConfig(**normalized)


class IndependentSoftResidualExperts(nn.Module):
    """Stage-two model with a frozen baseline and independent full experts."""

    def __init__(
        self,
        base_config: CopperIntervalPredictorConfig,
        config: SoftResidualExpertsConfig | None = None,
    ) -> None:
        super().__init__()
        if base_config.prediction_mode != "bounds":
            raise ValueError("stage-one model must use prediction_mode='bounds'")
        self.base_config = base_config
        self.config = config or SoftResidualExpertsConfig()
        self.global_model = CopperIntervalPredictor(base_config)
        self.experts = nn.ModuleList(
            CopperIntervalPredictor(deepcopy(base_config))
            for _ in range(self.config.num_experts)
        )

        fusion_dim = self._fusion_dim(base_config)
        gate_input_dim = fusion_dim * (self.config.num_experts + 1)
        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, self.config.gate_hidden_dim),
            nn.ReLU(),
            nn.Dropout(base_config.dropout),
            nn.Linear(self.config.gate_hidden_dim, self.config.num_experts + 1),
        )
        output_layer = self.gate[-1]
        if isinstance(output_layer, nn.Linear):
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)
            output_layer.bias.data[0] = 2.0
        self.register_buffer("residual_scale", torch.tensor(0.0))
        self.freeze_global_model()

    @staticmethod
    def _fusion_dim(config: CopperIntervalPredictorConfig) -> int:
        if config.model_variant == "cnn_only":
            return config.cnn_output_dim
        graph_dim = config.gae_embedding_dim * 2
        if config.fusion_mode == "branch_attention":
            return config.cnn_output_dim + graph_dim
        return config.cnn_output_dim + graph_dim * 3

    def initialize_from_stage_one(self, state_dict: Mapping[str, Tensor]) -> None:
        """Clone a pretrained stage-one predictor into the baseline and experts."""

        self.global_model.load_state_dict(state_dict)
        for expert in self.experts:
            expert.load_state_dict(state_dict)
        self.freeze_global_model()

    def freeze_global_model(self) -> None:
        """Keep the stage-one predictor fixed as the stable fallback."""

        self.global_model.requires_grad_(False)
        self.global_model.eval()

    def train(self, mode: bool = True) -> IndependentSoftResidualExperts:
        super().train(mode)
        self.global_model.eval()
        return self

    def serializable_config(self) -> dict[str, Any]:
        return {
            "base_model_config": asdict(self.base_config),
            "soft_residual_config": asdict(self.config),
        }

    def set_residual_scale(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("residual scale must be between 0 and 1")
        self.residual_scale.fill_(value)

    def forward(
        self,
        cnn_x: Tensor,
        market_x: Tensor,
        market_adj: Tensor,
        demand_x: Tensor,
        demand_adj: Tensor,
        supply_x: Tensor,
        supply_adj: Tensor,
        width_state_x: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        model_inputs = (
            cnn_x,
            market_x,
            market_adj,
            demand_x,
            demand_adj,
            supply_x,
            supply_adj,
            width_state_x,
        )
        with torch.no_grad():
            global_prediction, global_aux = self.global_model(
                *model_inputs, return_aux=True
            )

        expert_predictions: list[Tensor] = []
        expert_embeddings: list[Tensor] = []
        expert_auxiliaries: list[dict[str, Tensor]] = []
        for expert in self.experts:
            expert_prediction, expert_aux = expert(*model_inputs, return_aux=True)
            expert_predictions.append(expert_prediction)
            expert_embeddings.append(expert_aux["fused_embedding"])
            expert_auxiliaries.append(expert_aux)

        global_center = global_prediction.mean(dim=1)
        global_half_range = (
            0.5 * (global_prediction[:, 1] - global_prediction[:, 0])
        ).clamp_min(self.config.half_range_epsilon)
        raw_expert_bounds = torch.stack(expert_predictions, dim=1)
        raw_expert_centers = raw_expert_bounds.mean(dim=2)
        raw_expert_half_ranges = (
            0.5 * (raw_expert_bounds[:, :, 1] - raw_expert_bounds[:, :, 0])
        ).clamp_min(self.config.half_range_epsilon)

        center_scale = self.config.center_residual_limit
        center_residuals = center_scale * torch.tanh(
            (raw_expert_centers - global_center[:, None]) / center_scale
        )
        half_log_scale = self.config.half_range_log_limit
        raw_half_log_ratios = torch.log(
            raw_expert_half_ranges / global_half_range[:, None]
        )
        half_log_residuals = half_log_scale * torch.tanh(
            raw_half_log_ratios / half_log_scale
        )
        candidate_centers = global_center[:, None] + center_residuals
        candidate_half_ranges = global_half_range[:, None] * torch.exp(
            half_log_residuals
        )
        candidate_bounds = torch.stack(
            [
                candidate_centers - candidate_half_ranges,
                candidate_centers + candidate_half_ranges,
            ],
            dim=-1,
        )

        gate_input = torch.cat(
            [global_aux["fused_embedding"], *expert_embeddings], dim=1
        )
        gate_logits = self.gate(gate_input)
        gate_weights = torch.softmax(
            gate_logits / self.config.gate_temperature, dim=1
        )
        expert_gate_weights = gate_weights[:, 1:]
        weighted_center_residual = (
            expert_gate_weights * center_residuals
        ).sum(dim=1)
        weighted_half_range_residual = (
            expert_gate_weights
            * (candidate_half_ranges - global_half_range[:, None])
        ).sum(dim=1)
        prediction_center = (
            global_center + self.residual_scale * weighted_center_residual
        )
        prediction_half_range = (
            global_half_range
            + self.residual_scale * weighted_half_range_residual
        ).clamp_min(self.config.half_range_epsilon)
        prediction = torch.stack(
            [
                prediction_center - prediction_half_range,
                prediction_center + prediction_half_range,
            ],
            dim=1,
        )

        if not return_aux:
            return prediction
        aux: dict[str, Tensor] = {
            "global_prediction": global_prediction,
            "global_fused_embedding": global_aux["fused_embedding"],
            "candidate_centers": candidate_centers,
            "candidate_half_ranges": candidate_half_ranges,
            "candidate_bounds": candidate_bounds,
            "center_residuals": center_residuals,
            "half_range_log_residuals": half_log_residuals,
            "gate_logits": gate_logits,
            "gate_weights": gate_weights,
            "global_gate_weight": gate_weights[:, 0],
            "expert_gate_weights": expert_gate_weights,
            "weighted_center_residual": weighted_center_residual,
            "weighted_half_range_residual": weighted_half_range_residual,
            "residual_scale": self.residual_scale.expand(global_center.shape[0]),
            "expert_embeddings": torch.stack(expert_embeddings, dim=1),
        }
        for graph_name in ("market", "demand", "supply"):
            key = f"a_{graph_name}_hat"
            if all(key in expert_aux for expert_aux in expert_auxiliaries):
                aux[f"expert_{key}"] = torch.stack(
                    [expert_aux[key] for expert_aux in expert_auxiliaries], dim=1
                )
        return prediction, aux


def model_from_soft_residual_checkpoint(
    checkpoint: Mapping[str, Any],
    device: torch.device,
) -> IndependentSoftResidualExperts:
    """Construct a stage-two model from its checkpoint dictionary."""

    config_data = checkpoint["soft_residual_model_config"]
    base_config = predictor_config_from_mapping(config_data["base_model_config"])
    residual_config = SoftResidualExpertsConfig(
        **config_data["soft_residual_config"]
    )
    model = IndependentSoftResidualExperts(base_config, residual_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model
