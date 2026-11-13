"""Predict the next-day LME copper interval with a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from copper_prediction.config import default_graph_specs  # noqa: E402
from copper_prediction.clusterwise import (  # noqa: E402
    gate_logits_cluster_ids,
    knn_cluster_ids,
    select_candidate_bounds,
)
from copper_prediction.gain_gate import model_from_oof_gain_checkpoint  # noqa: E402
from copper_prediction.dataset import (  # noqa: E402
    CopperCNNSampleBuilder,
    CopperGraphSampleBuilder,
    CopperInputNormalizer,
    CopperModelInputs,
    eoi_feature_enabled_from_checkpoint,
    eoi_publication_lag_from_checkpoint,
    input_normalizer_from_checkpoint,
)
from copper_prediction.io import load_asset_frames, load_copper_frame  # noqa: E402
from copper_prediction.model import CopperIntervalPredictor, CopperIntervalPredictorConfig  # noqa: E402
from copper_prediction.soft_residual import model_from_soft_residual_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "models" / "best_model.pt")
    parser.add_argument("--date", default="latest", help="Prediction date t, e.g. 2024-12-31, or 'latest'.")
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV path for the prediction result.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def close_at(copper_frame: pd.DataFrame, date: pd.Timestamp) -> float:
    lower_to_original = {str(col).lower(): col for col in copper_frame.columns}
    close_col = lower_to_original.get("close") or lower_to_original.get("settlement")
    if close_col is None:
        raise KeyError("LME Copper data must contain a close or settlement column")
    return float(copper_frame.loc[date, close_col])


def latest_valid_input_date(
    builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder,
    copper_frame: pd.DataFrame,
) -> pd.Timestamp:
    for date in reversed(list(pd.to_datetime(copper_frame.index).sort_values())):
        try:
            builder.build_inputs(date)
        except Exception:
            continue
        return pd.Timestamp(date)
    raise ValueError("could not find any date that can build model inputs")


def tensorize(
    inputs: CopperModelInputs,
    device: torch.device,
    input_normalizer: CopperInputNormalizer | None = None,
) -> dict[str, torch.Tensor]:
    if input_normalizer is not None:
        inputs = input_normalizer.transform_inputs(inputs)
    tensors = {
        "cnn_x": torch.from_numpy(inputs.cnn_x).float().unsqueeze(0).to(device),
        "width_state_x": torch.from_numpy(inputs.width_state_x).float().unsqueeze(0).to(device),
    }
    optional_inputs = {
        "market_x": inputs.market_x,
        "market_adj": inputs.market_adj,
        "demand_x": inputs.demand_x,
        "demand_adj": inputs.demand_adj,
        "supply_x": inputs.supply_x,
        "supply_adj": inputs.supply_adj,
    }
    for name, values in optional_inputs.items():
        if values is not None:
            tensors[name] = torch.from_numpy(values).float().unsqueeze(0).to(device)
    return tensors


def model_from_checkpoint(
    checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint: Any = torch.load(checkpoint_path, map_location=device)
    if (
        isinstance(checkpoint, dict)
        and checkpoint.get("checkpoint_type") == "oof_continuous_gain_gate"
    ):
        return model_from_oof_gain_checkpoint(checkpoint, device), checkpoint
    if (
        isinstance(checkpoint, dict)
        and checkpoint.get("checkpoint_type")
        == "independent_soft_residual_experts"
    ):
        return model_from_soft_residual_checkpoint(checkpoint, device), checkpoint
    config_data = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    if config_data:
        for tuple_key in (
            "cnn_channels",
            "mlp_hidden_dims",
            "width_specialist_channels",
            "width_specialist_windows",
        ):
            if tuple_key in config_data:
                config_data[tuple_key] = tuple(config_data[tuple_key])
        config = CopperIntervalPredictorConfig(**config_data)
    else:
        config = CopperIntervalPredictorConfig()

    model = CopperIntervalPredictor(config).to(device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    checkpoint_data = checkpoint if isinstance(checkpoint, dict) else {}
    return model, checkpoint_data


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    model, checkpoint = model_from_checkpoint(args.checkpoint, device)
    uses_graph_data = bool(
        checkpoint.get(
            "uses_graph_data",
            checkpoint.get("run_config", {}).get(
                "uses_graph_data",
                not (
                    isinstance(model, CopperIntervalPredictor)
                    and model.config.model_variant == "cnn_only"
                ),
            ),
        )
    )
    eoi_publication_lag = eoi_publication_lag_from_checkpoint(checkpoint)
    eoi_feature_enabled = eoi_feature_enabled_from_checkpoint(checkpoint)
    if uses_graph_data:
        graph_specs = default_graph_specs()
        asset_frames = load_asset_frames(args.raw_dir, graph_specs, args.manifest)
        copper_frame = asset_frames["LME Copper"]
        builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder = (
            CopperGraphSampleBuilder(
                copper_frame,
                asset_frames,
                graph_specs,
                eoi_publication_lag=eoi_publication_lag,
                eoi_feature_enabled=eoi_feature_enabled,
            )
        )
    else:
        copper_frame = load_copper_frame(args.raw_dir, args.manifest)
        builder = CopperCNNSampleBuilder(
            copper_frame,
            eoi_publication_lag=eoi_publication_lag,
            eoi_feature_enabled=eoi_feature_enabled,
        )

    if args.date == "latest":
        date = latest_valid_input_date(builder, copper_frame)
    else:
        date = pd.Timestamp(args.date)

    inputs = builder.build_inputs(date)
    close_t = close_at(copper_frame, date)
    input_normalizer = input_normalizer_from_checkpoint(checkpoint)

    with torch.no_grad():
        prediction, aux = model(
            **tensorize(inputs, device, input_normalizer),
            return_aux=True,
        )
        selected_cluster: int | None = None
        if (
            isinstance(model, CopperIntervalPredictor)
            and model.config.prediction_mode == "clusterwise"
        ):
            clusterwise_state = checkpoint.get("clusterwise_state")
            if model.config.clusterwise_gate:
                if "clusterwise_gate_logits" not in aux:
                    raise ValueError("joint Clusterwise gate logits are missing")
                gate_threshold = (
                    float(clusterwise_state.get("gate_threshold", 0.5))
                    if clusterwise_state is not None
                    else 0.5
                )
                cluster_ids = gate_logits_cluster_ids(
                    aux["clusterwise_gate_logits"],
                    model.config.clusterwise_num_clusters,
                    gate_threshold,
                )
            elif clusterwise_state is None:
                raise ValueError(
                    "clusterwise checkpoint does not contain an out-of-sample KNN state"
                )
            else:
                cluster_ids = knn_cluster_ids(
                    aux["clusterwise_embedding"],
                    clusterwise_state,
                    model.config.clusterwise_num_clusters,
                )
            prediction = select_candidate_bounds(
                aux["clusterwise_candidate_bounds"], cluster_ids
            )
            selected_cluster = int(cluster_ids[0].cpu())

    low_return = float(prediction[0, 0].cpu())
    high_return = float(prediction[0, 1].cpu())
    pred_low = close_t * (1.0 + low_return)
    pred_high = close_t * (1.0 + high_return)

    if pred_low > pred_high:
        print("Warning: predicted low is above predicted high. The raw model outputs are shown unchanged.")

    result_row = {
        "date": date,
        "close": close_t,
        "pred_low_return": low_return,
        "pred_high_return": high_return,
        "pred_low_price": pred_low,
        "pred_high_price": pred_high,
    }
    if selected_cluster is not None:
        result_row["model_cluster"] = selected_cluster
    is_gain_gate = "predicted_gains" in aux
    if "residual_scale" in aux and not is_gain_gate:
        result_row["residual_scale"] = float(aux["residual_scale"][0].cpu())
    if "gate_weights" in aux and not is_gain_gate:
        gate_weights = aux["gate_weights"][0].detach().cpu()
        result_row["global_gate_weight"] = float(gate_weights[0])
        for expert_index in range(1, len(gate_weights)):
            result_row[f"expert_{expert_index - 1}_gate_weight"] = float(
                gate_weights[expert_index]
            )
    if "predicted_gains" in aux:
        for expert_index, gain in enumerate(aux["predicted_gains"][0].cpu()):
            result_row[f"expert_{expert_index}_predicted_gain"] = float(gain)
        result_row["gain_gate_selected_expert"] = int(
            aux["selected_expert"][0].cpu()
        )
        result_row["gain_gate_confidence"] = float(
            aux["expert_confidence"][0].cpu()
        )
        result_row["gain_gate_residual_scale"] = float(
            aux["routing_residual_scale"][0].cpu()
        )
    if "branch_attention" in aux:
        attention = aux["branch_attention"][0].detach().cpu()
        result_row.update(
            {
                "market_attention": float(attention[0]),
                "demand_attention": float(attention[1]),
                "supply_attention": float(attention[2]),
            }
        )

    result = pd.DataFrame([result_row])

    print(result.to_string(index=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()
