"""Continuous out-of-fold gain routing for residual experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ContinuousGainGateConfig:
    input_dim: int
    num_experts: int = 2
    hidden_dim: int = 32
    dropout: float = 0.1
    gain_scale: float = 10_000.0

    def __post_init__(self) -> None:
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive")
        if self.num_experts < 2:
            raise ValueError("num_experts must be at least 2")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be between 0 and 1")
        if self.gain_scale <= 0:
            raise ValueError("gain_scale must be positive")


class ContinuousGainGate(nn.Module):
    """Predict each expert's scaled loss reduction relative to the baseline."""

    def __init__(self, config: ContinuousGainGateConfig) -> None:
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_experts),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)


def gain_gate_features(
    global_embedding: Tensor,
    global_prediction: Tensor,
    candidate_bounds: Tensor,
    epsilon: float = 1e-6,
) -> Tensor:
    """Build inference-safe routing features from frozen global information."""

    if global_embedding.ndim != 2:
        raise ValueError("global_embedding must have shape (batch, features)")
    if global_prediction.ndim != 2 or global_prediction.shape[1] != 2:
        raise ValueError("global_prediction must have shape (batch, 2)")
    if candidate_bounds.ndim != 3 or candidate_bounds.shape[2] != 2:
        raise ValueError("candidate_bounds must have shape (batch, experts, 2)")
    if candidate_bounds.shape[0] != global_prediction.shape[0]:
        raise ValueError("candidate and global batch sizes must match")

    global_center = global_prediction.mean(dim=1, keepdim=True)
    global_half_range = (
        0.5 * (global_prediction[:, 1] - global_prediction[:, 0])
    ).clamp_min(epsilon)[:, None]
    candidate_centers = candidate_bounds.mean(dim=2)
    candidate_half_ranges = (
        0.5 * (candidate_bounds[:, :, 1] - candidate_bounds[:, :, 0])
    ).clamp_min(epsilon)
    center_residuals = candidate_centers - global_center
    half_range_log_ratios = torch.log(candidate_half_ranges / global_half_range)
    center_spread = candidate_centers.std(dim=1, unbiased=False, keepdim=True)
    half_range_spread = candidate_half_ranges.std(
        dim=1, unbiased=False, keepdim=True
    )
    return torch.cat(
        [
            global_embedding,
            global_center,
            global_half_range,
            center_residuals,
            half_range_log_ratios,
            center_spread,
            half_range_spread,
        ],
        dim=1,
    )


def expert_gain_targets(
    global_prediction: Tensor,
    candidate_bounds: Tensor,
    target: Tensor,
    gain_scale: float = 10_000.0,
) -> Tensor:
    """Return scaled center/half-range loss reductions for every expert."""

    global_center = global_prediction.mean(dim=1, keepdim=True)
    global_half_range = 0.5 * (
        global_prediction[:, 1] - global_prediction[:, 0]
    )[:, None]
    candidate_centers = candidate_bounds.mean(dim=2)
    candidate_half_ranges = 0.5 * (
        candidate_bounds[:, :, 1] - candidate_bounds[:, :, 0]
    )
    target_center = target.mean(dim=1, keepdim=True)
    target_half_range = 0.5 * (target[:, 1] - target[:, 0])[:, None]
    global_loss = (global_center - target_center).pow(2) + (
        global_half_range - target_half_range
    ).pow(2)
    expert_loss = (candidate_centers - target_center).pow(2) + (
        candidate_half_ranges - target_half_range
    ).pow(2)
    return gain_scale * (global_loss - expert_loss)


def route_from_predicted_gains(
    global_prediction: Tensor,
    candidate_bounds: Tensor,
    predicted_gains: Tensor,
    threshold: float,
    temperature: float,
    residual_scale: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Blend the most promising expert with the global fallback."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0 <= residual_scale <= 1:
        raise ValueError("residual_scale must be between 0 and 1")
    best_gain, best_expert = predicted_gains.max(dim=1)
    confidence = torch.sigmoid((best_gain - threshold) / temperature)
    confidence = residual_scale * confidence
    sample_indices = torch.arange(global_prediction.shape[0], device=global_prediction.device)
    selected_candidate = candidate_bounds[sample_indices, best_expert]
    prediction = global_prediction + confidence[:, None] * (
        selected_candidate - global_prediction
    )
    return prediction, {
        "predicted_gain": best_gain,
        "selected_expert": best_expert,
        "expert_confidence": confidence,
    }


class OOFGainRoutedPredictor(nn.Module):
    """Inference wrapper combining frozen experts and an OOF-trained gain gate."""

    def __init__(
        self,
        expert_model: nn.Module,
        gain_gate: ContinuousGainGate,
        normalization: Mapping[str, Tensor],
        routing: Mapping[str, float],
        expert_order: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.expert_model = expert_model
        self.gain_gate = gain_gate
        self.register_buffer("feature_mean", normalization["feature_mean"].clone())
        self.register_buffer("feature_std", normalization["feature_std"].clone())
        self.register_buffer("gain_mean", normalization["gain_mean"].clone())
        self.register_buffer("gain_std", normalization["gain_std"].clone())
        self.threshold = float(routing["threshold"])
        self.temperature = float(routing["temperature"])
        self.residual_scale = float(routing["residual_scale"])
        order = (
            list(range(gain_gate.config.num_experts))
            if expert_order is None
            else expert_order
        )
        self.register_buffer(
            "expert_order", torch.as_tensor(order, dtype=torch.long)
        )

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
        _, expert_aux = self.expert_model(
            cnn_x,
            market_x,
            market_adj,
            demand_x,
            demand_adj,
            supply_x,
            supply_adj,
            width_state_x,
            return_aux=True,
        )
        candidate_bounds = expert_aux["candidate_bounds"].index_select(
            1, self.expert_order
        )
        features = gain_gate_features(
            expert_aux["global_fused_embedding"],
            expert_aux["global_prediction"],
            candidate_bounds,
        )
        normalized_features = (features - self.feature_mean) / self.feature_std
        normalized_gains = self.gain_gate(normalized_features)
        predicted_gains = normalized_gains * self.gain_std + self.gain_mean
        prediction, route_aux = route_from_predicted_gains(
            expert_aux["global_prediction"],
            candidate_bounds,
            predicted_gains,
            self.threshold,
            self.temperature,
            self.residual_scale,
        )
        if not return_aux:
            return prediction
        return prediction, {
            **expert_aux,
            **route_aux,
            "predicted_gains": predicted_gains,
            "canonical_candidate_bounds": candidate_bounds,
            "routing_threshold": prediction.new_full(
                (prediction.shape[0],), self.threshold
            ),
            "routing_temperature": prediction.new_full(
                (prediction.shape[0],), self.temperature
            ),
            "routing_residual_scale": prediction.new_full(
                (prediction.shape[0],), self.residual_scale
            ),
        }


def model_from_oof_gain_checkpoint(
    checkpoint: Mapping[str, Any],
    device: torch.device,
) -> OOFGainRoutedPredictor:
    """Restore an OOF continuous-gain routed expert checkpoint."""

    from .soft_residual import (  # noqa: PLC0415
        IndependentSoftResidualExperts,
        SoftResidualExpertsConfig,
        predictor_config_from_mapping,
    )

    expert_config_data = checkpoint["expert_model_config"]
    base_config = predictor_config_from_mapping(
        expert_config_data["base_model_config"]
    )
    residual_config = SoftResidualExpertsConfig(
        **expert_config_data["soft_residual_config"]
    )
    expert_model = IndependentSoftResidualExperts(
        base_config, residual_config
    ).to(device)
    expert_model.load_state_dict(checkpoint["expert_model_state_dict"])
    expert_model.eval()
    gain_gate = ContinuousGainGate(
        ContinuousGainGateConfig(**checkpoint["gain_gate_config"])
    ).to(device)
    gain_gate.load_state_dict(checkpoint["gain_gate_state_dict"])
    gain_gate.eval()
    normalization = {
        key: value.to(device)
        for key, value in checkpoint["normalization"].items()
    }
    model = OOFGainRoutedPredictor(
        expert_model,
        gain_gate,
        normalization,
        checkpoint["routing"],
        checkpoint.get("final_expert_order"),
    ).to(device)
    model.eval()
    return model
