"""Smoke test the PyTorch model forward pass with random tensors."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    try:
        import torch
    except ModuleNotFoundError:
        print("torch is not installed. Install requirements.txt before running the model forward smoke test.")
        return

    from copper_prediction.model import CopperIntervalPredictor, CopperIntervalPredictorConfig

    batch_size = 4
    batch = {
        "cnn_x": torch.randn(batch_size, 10, 20),
        "width_state_x": torch.randn(batch_size, 25),
        "market_x": torch.randn(batch_size, 20, 8),
        "market_adj": torch.eye(20).repeat(batch_size, 1, 1),
        "demand_x": torch.randn(batch_size, 18, 8),
        "demand_adj": torch.eye(18).repeat(batch_size, 1, 1),
        "supply_x": torch.randn(batch_size, 20, 8),
        "supply_adj": torch.eye(20).repeat(batch_size, 1, 1),
    }

    configs = [
        ("v0_cnn_only", CopperIntervalPredictorConfig(model_variant="cnn_only")),
        ("v1_gcn_concat", CopperIntervalPredictorConfig(graph_encoder="gcn", fusion_mode="concat")),
        (
            "v1b_global_center_half",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="center_half",
            ),
        ),
        (
            "v1c_segmented_max_center_half",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="center_half",
                cnn_pooling="segmented_max",
                cnn_pool_size=5,
            ),
        ),
        (
            "v1d_width_specialist",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="bounds",
                width_specialist=True,
            ),
        ),
        (
            "v1e_width_specialist_state",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="bounds",
                width_specialist=True,
                width_state_features=True,
            ),
        ),
        (
            "v1f_width_specialist_range_only",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="bounds",
                width_specialist=True,
                width_specialist_channels=(5,),
            ),
        ),
        (
            "v1g_width_specialist_multiscale_range",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="bounds",
                width_specialist=True,
                width_specialist_channels=(5,),
                width_specialist_multiscale=True,
                width_specialist_windows=(3, 5, 20),
            ),
        ),
        (
            "v1h_width_specialist_residual_multiscale_range",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="bounds",
                width_specialist=True,
                width_specialist_channels=(5,),
                width_specialist_multiscale=True,
                width_specialist_windows=(3, 5, 20),
                width_specialist_multiscale_fusion="residual",
            ),
        ),
        (
            "v1i_paper_shallow_center_range_width",
            CopperIntervalPredictorConfig(
                model_variant="cnn_only",
                prediction_mode="bounds",
                center_head_mode="paper_shallow_cnn",
                center_specialist_channels=tuple(range(10)),
                width_specialist=True,
                width_specialist_channels=(5,),
                cnn_normalization="none",
            ),
        ),
        (
            "v1j_paper_shallow_avg_center_range_width",
            CopperIntervalPredictorConfig(
                model_variant="cnn_only",
                prediction_mode="bounds",
                center_head_mode="paper_shallow_cnn",
                center_specialist_channels=tuple(range(10)),
                paper_center_pooling="avg",
                width_specialist=True,
                width_specialist_channels=(5,),
                cnn_normalization="none",
            ),
        ),
        (
            "v1k_paper_shallow_max_min_center_range_width",
            CopperIntervalPredictorConfig(
                model_variant="cnn_only",
                prediction_mode="bounds",
                center_head_mode="paper_shallow_cnn",
                center_specialist_channels=tuple(range(10)),
                paper_center_pooling="max_min",
                width_specialist=True,
                width_specialist_channels=(5,),
                cnn_normalization="none",
            ),
        ),
        ("v2_gcn_branch_attention", CopperIntervalPredictorConfig(graph_encoder="gcn", fusion_mode="branch_attention")),
        ("v3_gat_branch_attention", CopperIntervalPredictorConfig(graph_encoder="gat", fusion_mode="branch_attention")),
        (
            "v4_clusterwise",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="clusterwise",
                clusterwise_num_clusters=2,
            ),
        ),
        (
            "v5_clusterwise_joint_gate",
            CopperIntervalPredictorConfig(
                graph_encoder="gcn",
                fusion_mode="concat",
                prediction_mode="clusterwise",
                clusterwise_num_clusters=2,
                clusterwise_gate=True,
            ),
        ),
    ]

    for name, config in configs:
        model = CopperIntervalPredictor(config)
        cluster_id = (
            torch.tensor([0, 1, 0, 1])
            if config.prediction_mode == "clusterwise"
            else None
        )
        prediction, aux = model(**batch, cluster_id=cluster_id, return_aux=True)
        print(f"model={name}")
        print("prediction", tuple(prediction.shape))
        print("v1_cnn", tuple(aux["v1_cnn"].shape))
        if "v2_market" in aux:
            print("v2_market", tuple(aux["v2_market"].shape))
            print("v3_demand", tuple(aux["v3_demand"].shape))
            print("v4_supply", tuple(aux["v4_supply"].shape))
        if "branch_attention" in aux:
            print("branch_attention", tuple(aux["branch_attention"].shape))
        if "market_gat_attention_1" in aux:
            print("market_gat_attention_1", tuple(aux["market_gat_attention_1"].shape))
            print("market_gat_attention_2", tuple(aux["market_gat_attention_2"].shape))
        if "clusterwise_candidate_bounds" in aux:
            print(
                "clusterwise_candidate_bounds",
                tuple(aux["clusterwise_candidate_bounds"].shape),
            )
        if "global_half_range" in aux:
            print("global_half_range", tuple(aux["global_half_range"].shape))
            print("half_range_positive", bool(torch.all(aux["global_half_range"] > 0)))
        if "width_specialist_recent_raw_residual" in aux:
            print(
                "width_specialist_base_raw_half_range",
                tuple(aux["width_specialist_base_raw_half_range"].shape),
            )
            print(
                "width_specialist_recent_raw_residual",
                tuple(aux["width_specialist_recent_raw_residual"].shape),
            )
        if "clusterwise_gate_logits" in aux:
            print("clusterwise_gate_logits", tuple(aux["clusterwise_gate_logits"].shape))


if __name__ == "__main__":
    main()
