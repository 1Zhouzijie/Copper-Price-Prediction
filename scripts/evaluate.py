"""Evaluate a trained copper interval model against time-series baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from copper_prediction.config import CNN_WINDOW, CORR_WINDOW, default_graph_specs  # noqa: E402
from copper_prediction.clusterwise import (  # noqa: E402
    gate_logits_cluster_ids,
    knn_cluster_ids,
    linear_gate_cluster_ids,
    select_candidate_bounds,
)
from copper_prediction.dataset import (  # noqa: E402
    CopperCNNSampleBuilder,
    CopperGraphSampleBuilder,
    CopperInputNormalizer,
    TorchCopperDataset,
    collate_copper_batch,
    eoi_feature_enabled_from_checkpoint,
    eoi_publication_lag_from_checkpoint,
    input_normalizer_from_checkpoint,
)
from copper_prediction.io import load_asset_frames, load_copper_frame  # noqa: E402
from copper_prediction.model import CopperIntervalPredictor, CopperIntervalPredictorConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clusterwise-gate", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--baseline-window", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--skip-date-validation", action="store_true")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def candidate_dates(
    copper_frame: pd.DataFrame,
    uses_graph_data: bool = True,
) -> list[pd.Timestamp]:
    dates = list(pd.to_datetime(copper_frame.index).sort_values())
    first_position = CORR_WINDOW if uses_graph_data else CNN_WINDOW - 1
    return dates[first_position:-1]


def filter_date_range(
    dates: list[pd.Timestamp],
    start_date: str | None,
    end_date: str | None,
) -> list[pd.Timestamp]:
    start = pd.to_datetime(start_date) if start_date else None
    end = pd.to_datetime(end_date) if end_date else None
    return [
        date
        for date in dates
        if (start is None or date >= start) and (end is None or date <= end)
    ]


def valid_dates(
    builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder,
    dates: list[pd.Timestamp],
    skip_validation: bool,
) -> list[pd.Timestamp]:
    if skip_validation:
        return dates

    valid: list[pd.Timestamp] = []
    failures: list[str] = []
    for index, date in enumerate(dates, start=1):
        try:
            builder.build(date)
        except Exception as exc:  # noqa: BLE001 - report and skip unusable dates
            if len(failures) < 10:
                failures.append(f"{date.date()}: {exc}")
            continue
        valid.append(date)
        if index == 1 or index % 50 == 0 or index == len(dates):
            print(f"Validated dates: {index}/{len(dates)}")

    if failures:
        print("Skipped some dates that could not build samples:")
        for failure in failures:
            print(f"  - {failure}")
    return valid


def split_dates(
    dates: list[pd.Timestamp],
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[pd.Timestamp]]:
    if not 0 < train_ratio < 1:
        raise ValueError("--train-ratio must be between 0 and 1")
    if not 0 <= val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1:
        raise ValueError("--train-ratio + --val-ratio must be less than 1")

    count = len(dates)
    train_end = max(1, int(count * train_ratio))
    val_end = min(max(train_end + 1, int(count * (train_ratio + val_ratio))), count)
    return {
        "train": dates[:train_end],
        "val": dates[train_end:val_end],
        "test": dates[val_end:],
    }


def model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[CopperIntervalPredictor, dict[str, Any]]:
    checkpoint: Any = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        checkpoint = {"model_state_dict": checkpoint}

    config_data = dict(checkpoint.get("config", {}))
    for tuple_key in (
        "cnn_channels",
        "mlp_hidden_dims",
        "width_specialist_channels",
        "width_specialist_windows",
    ):
        if tuple_key in config_data:
            config_data[tuple_key] = tuple(config_data[tuple_key])
    config = CopperIntervalPredictorConfig(**config_data)

    model = CopperIntervalPredictor(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def model_predictions(
    model: CopperIntervalPredictor,
    builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder,
    dates: list[pd.Timestamp],
    batch_size: int,
    device: torch.device,
    input_normalizer: CopperInputNormalizer | None = None,
    clusterwise_state: dict[str, Any] | None = None,
    clusterwise_gate_state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    loader = DataLoader(
        TorchCopperDataset(builder, dates, input_normalizer),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_copper_batch,
    )
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    cluster_ids: list[np.ndarray] = []
    candidate_bounds: list[np.ndarray] = []

    with torch.no_grad():
        for batch_index, raw_batch in enumerate(loader, start=1):
            model_inputs = {
                key: value.to(device)
                for key, value in raw_batch.items()
                if key not in {"date", "target"}
            }
            prediction, aux = model(**model_inputs, return_aux=True)
            if model.config.prediction_mode == "clusterwise":
                if clusterwise_gate_state is not None:
                    selected_clusters = linear_gate_cluster_ids(
                        aux["clusterwise_embedding"],
                        clusterwise_gate_state,
                        model.config.clusterwise_num_clusters,
                    )
                elif model.config.clusterwise_gate:
                    if "clusterwise_gate_logits" not in aux:
                        raise ValueError("joint Clusterwise gate logits are missing")
                    gate_threshold = (
                        float(clusterwise_state.get("gate_threshold", 0.5))
                        if clusterwise_state is not None
                        else 0.5
                    )
                    selected_clusters = gate_logits_cluster_ids(
                        aux["clusterwise_gate_logits"],
                        model.config.clusterwise_num_clusters,
                        gate_threshold,
                    )
                elif clusterwise_state is None:
                    raise ValueError(
                        "clusterwise checkpoint does not contain an out-of-sample KNN state"
                    )
                else:
                    selected_clusters = knn_cluster_ids(
                        aux["clusterwise_embedding"],
                        clusterwise_state,
                        model.config.clusterwise_num_clusters,
                    )
                prediction = select_candidate_bounds(
                    aux["clusterwise_candidate_bounds"], selected_clusters
                )
                cluster_ids.append(selected_clusters.detach().cpu().numpy())
                candidate_bounds.append(
                    aux["clusterwise_candidate_bounds"].detach().cpu().numpy()
                )
            predictions.append(prediction.detach().cpu().numpy())
            targets.append(raw_batch["target"].numpy())
            print(f"Evaluated batches: {batch_index}/{len(loader)}")

    selected_cluster_ids = np.concatenate(cluster_ids) if cluster_ids else None
    all_candidate_bounds = (
        np.concatenate(candidate_bounds, axis=0) if candidate_bounds else None
    )
    return (
        np.vstack(predictions),
        np.vstack(targets),
        selected_cluster_ids,
        all_candidate_bounds,
    )


def cluster_usage_entropy(cluster_ids: np.ndarray, num_clusters: int) -> float:
    counts = np.bincount(cluster_ids, minlength=num_clusters).astype(float)
    probabilities = counts / counts.sum()
    positive = probabilities > 0
    if num_clusters <= 1:
        return 0.0
    return float(
        -np.sum(probabilities[positive] * np.log(probabilities[positive]))
        / np.log(num_clusters)
    )


def clusterwise_oracle_outputs(
    candidate_bounds: np.ndarray,
    target: np.ndarray,
    center_weight: float,
    half_range_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if candidate_bounds.ndim != 3 or candidate_bounds.shape[2] != 2:
        raise ValueError("candidate_bounds must have shape (samples, clusters, 2)")
    if target.shape != (candidate_bounds.shape[0], 2):
        raise ValueError("target must have shape (samples, 2)")

    candidate_centers = candidate_bounds.mean(axis=2)
    candidate_half_ranges = 0.5 * (
        candidate_bounds[:, :, 1] - candidate_bounds[:, :, 0]
    )
    target_centers = target.mean(axis=1, keepdims=True)
    target_half_ranges = 0.5 * (target[:, 1] - target[:, 0])[:, None]
    residuals = center_weight * np.square(candidate_centers - target_centers)
    residuals += half_range_weight * np.square(
        candidate_half_ranges - target_half_ranges
    )
    oracle_cluster_ids = residuals.argmin(axis=1)
    sample_indices = np.arange(candidate_bounds.shape[0])
    oracle_prediction = candidate_bounds[sample_indices, oracle_cluster_ids]
    return oracle_prediction, oracle_cluster_ids, residuals


def clusterwise_diagnostic_row(
    candidate_bounds: np.ndarray,
    target: np.ndarray,
    selected_cluster_ids: np.ndarray,
    oracle_prediction: np.ndarray,
    oracle_cluster_ids: np.ndarray,
    residuals: np.ndarray,
    routing_method: str,
) -> dict[str, float | int | str]:
    samples, num_clusters, _ = candidate_bounds.shape
    sample_indices = np.arange(samples)
    selected_objective = residuals[sample_indices, selected_cluster_ids]
    oracle_objective = residuals[sample_indices, oracle_cluster_ids]
    model_prediction = candidate_bounds[sample_indices, selected_cluster_ids]
    model_mae = float(np.abs(model_prediction - target).mean())
    oracle_mae = float(np.abs(oracle_prediction - target).mean())

    pairwise_distances = [
        float(np.abs(candidate_bounds[:, left] - candidate_bounds[:, right]).mean())
        for left in range(num_clusters)
        for right in range(left + 1, num_clusters)
    ]
    row: dict[str, float | int | str] = {
        "samples": samples,
        "num_clusters": num_clusters,
        "routing_method": routing_method,
        f"{routing_method}_oracle_agreement_rate": float(
            np.mean(selected_cluster_ids == oracle_cluster_ids)
        ),
        f"{routing_method}_objective_mse": float(selected_objective.mean()),
        "oracle_objective_mse": float(oracle_objective.mean()),
        "objective_gate_regret": float(
            (selected_objective - oracle_objective).mean()
        ),
        f"{routing_method}_return_mae": model_mae,
        "oracle_return_mae": oracle_mae,
        "return_mae_gate_regret": model_mae - oracle_mae,
        f"{routing_method}_cluster_usage_entropy": cluster_usage_entropy(
            selected_cluster_ids, num_clusters
        ),
        "oracle_cluster_usage_entropy": cluster_usage_entropy(
            oracle_cluster_ids, num_clusters
        ),
        "mean_pairwise_expert_return_distance": float(
            np.mean(pairwise_distances)
        ),
    }
    for cluster_index in range(num_clusters):
        knn_count = int(np.sum(selected_cluster_ids == cluster_index))
        oracle_count = int(np.sum(oracle_cluster_ids == cluster_index))
        expert_mae = float(
            np.abs(candidate_bounds[:, cluster_index] - target).mean()
        )
        row[f"{routing_method}_cluster_{cluster_index}_count"] = knn_count
        row[f"{routing_method}_cluster_{cluster_index}_share"] = knn_count / samples
        row[f"oracle_cluster_{cluster_index}_count"] = oracle_count
        row[f"oracle_cluster_{cluster_index}_share"] = oracle_count / samples
        row[f"expert_{cluster_index}_return_mae"] = expert_mae
    return row


def required_series(frame: pd.DataFrame, *names: str) -> pd.Series:
    columns = {str(column).lower(): column for column in frame.columns}
    for name in names:
        column = columns.get(name.lower())
        if column is not None:
            return pd.to_numeric(frame[column], errors="coerce")
    raise KeyError(f"missing required column, expected one of {names}")


def realized_interval_returns(copper_frame: pd.DataFrame) -> pd.DataFrame:
    close = required_series(copper_frame, "close", "settlement")
    low = required_series(copper_frame, "low")
    high = required_series(copper_frame, "high")
    return pd.DataFrame(
        {
            "low_return": (low.shift(-1) - close) / close,
            "high_return": (high.shift(-1) - close) / close,
        },
        index=copper_frame.index,
    ).dropna()


def baseline_predictions(
    target_history: pd.DataFrame,
    dates: list[pd.Timestamp],
    window: int,
) -> dict[str, np.ndarray]:
    if window < 1:
        raise ValueError("--baseline-window must be at least 1")

    previous: list[np.ndarray] = []
    rolling_mean: list[np.ndarray] = []
    for date in dates:
        known_history = target_history.loc[target_history.index < date]
        if known_history.empty:
            raise ValueError(f"no baseline history available before {date.date()}")
        previous.append(known_history.iloc[-1].to_numpy(dtype=np.float32))
        rolling_mean.append(known_history.tail(window).mean().to_numpy(dtype=np.float32))
    return {
        "previous_interval": np.vstack(previous),
        f"rolling_mean_{window}": np.vstack(rolling_mean),
    }


def metric_row(
    method: str,
    prediction: np.ndarray,
    target: np.ndarray,
    close: np.ndarray,
) -> dict[str, float | int | str]:
    errors = prediction - target
    absolute_errors = np.abs(errors)
    price_errors = absolute_errors * close[:, None]
    predicted_width = prediction[:, 1] - prediction[:, 0]
    actual_width = target[:, 1] - target[:, 0]
    predicted_center = prediction.mean(axis=1)
    actual_center = target.mean(axis=1)
    predicted_half_range = 0.5 * predicted_width
    actual_half_range = 0.5 * actual_width
    standard_deviation_ddof = 1 if len(target) > 1 else 0
    predicted_center_std = float(
        np.std(predicted_center, ddof=standard_deviation_ddof)
    )
    actual_center_std = float(np.std(actual_center, ddof=standard_deviation_ddof))
    center_std_ratio = (
        predicted_center_std / actual_center_std
        if actual_center_std > 0
        else float("nan")
    )
    center_correlation = (
        float(np.corrcoef(predicted_center, actual_center)[0, 1])
        if len(target) > 1 and predicted_center_std > 0 and actual_center_std > 0
        else float("nan")
    )
    center_spearman = (
        float(
            pd.Series(predicted_center).corr(
                pd.Series(actual_center), method="spearman"
            )
        )
        if len(target) > 1 and predicted_center_std > 0 and actual_center_std > 0
        else float("nan")
    )
    predicted_width_std = float(
        np.std(predicted_width, ddof=standard_deviation_ddof)
    )
    actual_width_std = float(np.std(actual_width, ddof=standard_deviation_ddof))
    width_std_ratio = (
        predicted_width_std / actual_width_std
        if actual_width_std > 0
        else float("nan")
    )
    width_correlation = (
        float(np.corrcoef(predicted_width, actual_width)[0, 1])
        if len(target) > 1 and predicted_width_std > 0 and actual_width_std > 0
        else float("nan")
    )
    prediction_std = np.std(prediction, axis=0, ddof=1)
    target_std = np.std(target, axis=0, ddof=1)
    std_ratio = np.divide(
        prediction_std,
        target_std,
        out=np.full(2, np.nan, dtype=float),
        where=target_std > 0,
    )

    correlations: list[float] = []
    for bound_index in range(2):
        if prediction_std[bound_index] == 0 or target_std[bound_index] == 0:
            correlations.append(float("nan"))
        else:
            correlations.append(
                float(np.corrcoef(prediction[:, bound_index], target[:, bound_index])[0, 1])
            )

    arv_denominator = float(np.square(target - target.mean(axis=0)).sum())
    arv_i = (
        float(np.square(errors).sum() / arv_denominator)
        if arv_denominator > 0
        else float("nan")
    )
    theil_denominator = float(np.square(np.diff(target, axis=0)).sum())
    theil_u_i = (
        float(np.square(errors[1:]).sum() / theil_denominator) ** 0.5
        if theil_denominator > 0
        else float("nan")
    )

    overlap_width = np.maximum(
        0.0,
        np.minimum(prediction[:, 1], target[:, 1])
        - np.maximum(prediction[:, 0], target[:, 0]),
    )
    valid_actual_width = actual_width > 0
    coverage_ratio = np.divide(
        overlap_width,
        actual_width,
        out=np.zeros_like(overlap_width),
        where=valid_actual_width,
    )

    return {
        "method": method,
        "samples": int(len(target)),
        "return_mae": float(absolute_errors.mean()),
        "return_mae_pct": float(absolute_errors.mean() * 100.0),
        "low_return_mae_pct": float(absolute_errors[:, 0].mean() * 100.0),
        "high_return_mae_pct": float(absolute_errors[:, 1].mean() * 100.0),
        "center_mae_pct": float(np.abs(predicted_center - actual_center).mean() * 100.0),
        "mean_predicted_center_pct": float(predicted_center.mean() * 100.0),
        "mean_actual_center_pct": float(actual_center.mean() * 100.0),
        "center_bias_pct": float((predicted_center - actual_center).mean() * 100.0),
        "center_predicted_std_pct": predicted_center_std * 100.0,
        "center_actual_std_pct": actual_center_std * 100.0,
        "center_std_ratio": center_std_ratio,
        "center_correlation": center_correlation,
        "center_spearman": center_spearman,
        "half_range_mae_pct": float(
            np.abs(predicted_half_range - actual_half_range).mean() * 100.0
        ),
        "return_rmse_pct": float(np.sqrt(np.square(errors).mean()) * 100.0),
        "price_mae": float(price_errors.mean()),
        "low_price_mae": float(price_errors[:, 0].mean()),
        "high_price_mae": float(price_errors[:, 1].mean()),
        "low_bias_pct": float(errors[:, 0].mean() * 100.0),
        "high_bias_pct": float(errors[:, 1].mean() * 100.0),
        "order_violation_rate": float(np.mean(prediction[:, 0] > prediction[:, 1])),
        "full_interval_coverage_rate": float(
            np.mean((prediction[:, 0] <= target[:, 0]) & (prediction[:, 1] >= target[:, 1]))
        ),
        "interval_coverage_ratio": float(coverage_ratio[valid_actual_width].mean()),
        "mean_predicted_width_pct": float(predicted_width.mean() * 100.0),
        "mean_actual_width_pct": float(actual_width.mean() * 100.0),
        "width_predicted_std_pct": predicted_width_std * 100.0,
        "width_actual_std_pct": actual_width_std * 100.0,
        "width_std_ratio": width_std_ratio,
        "width_correlation": width_correlation,
        "low_predicted_std_pct": float(prediction_std[0] * 100.0),
        "high_predicted_std_pct": float(prediction_std[1] * 100.0),
        "low_actual_std_pct": float(target_std[0] * 100.0),
        "high_actual_std_pct": float(target_std[1] * 100.0),
        "low_std_ratio": float(std_ratio[0]),
        "high_std_ratio": float(std_ratio[1]),
        "low_correlation": correlations[0],
        "high_correlation": correlations[1],
        "arv_i": arv_i,
        "theil_u_i": theil_u_i,
    }


def add_price_columns(
    frame: pd.DataFrame,
    method: str,
    prediction: np.ndarray,
) -> None:
    frame[f"{method}_low_return"] = prediction[:, 0]
    frame[f"{method}_high_return"] = prediction[:, 1]
    frame[f"{method}_low_price"] = frame["close"] * (1.0 + prediction[:, 0])
    frame[f"{method}_high_price"] = frame["close"] * (1.0 + prediction[:, 1])


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    output_dir = args.output_dir or args.checkpoint.parent / "evaluation"

    model, checkpoint = model_from_checkpoint(args.checkpoint, device)
    uses_graph_data = bool(
        checkpoint.get(
            "uses_graph_data",
            checkpoint.get("run_config", {}).get(
                "uses_graph_data",
                model.config.model_variant != "cnn_only",
            ),
        )
    )
    eoi_publication_lag = eoi_publication_lag_from_checkpoint(checkpoint)
    eoi_feature_enabled = eoi_feature_enabled_from_checkpoint(checkpoint)

    print(f"Loading data from {args.raw_dir}")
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

    saved_data_range = checkpoint.get("run_config", {}).get("data_split", {}).get(
        "all", {}
    )
    start_date = args.start_date or saved_data_range.get("start")
    end_date = args.end_date or saved_data_range.get("end")
    dates = candidate_dates(copper_frame, uses_graph_data)
    dates = filter_date_range(dates, start_date, end_date)
    dates = valid_dates(builder, dates, args.skip_date_validation)
    if len(dates) < 10:
        raise ValueError(f"not enough valid samples to evaluate: {len(dates)}")

    saved_split = checkpoint.get("run_config", {}).get("data_split", {}).get(
        args.split, {}
    )
    if (
        args.start_date is None
        and args.end_date is None
        and saved_split.get("start") is not None
        and saved_split.get("end") is not None
    ):
        evaluation_dates = filter_date_range(
            dates,
            saved_split["start"],
            saved_split["end"],
        )
    else:
        date_splits = split_dates(dates, args.train_ratio, args.val_ratio)
        evaluation_dates = date_splits[args.split]
    if args.limit_samples is not None:
        evaluation_dates = evaluation_dates[: args.limit_samples]
    if not evaluation_dates:
        raise ValueError(f"{args.split} split is empty")

    print(
        f"Evaluation split: {args.split} ({len(evaluation_dates)} samples, "
        f"{evaluation_dates[0].date()} -> {evaluation_dates[-1].date()})"
    )
    print(f"Device: {device}")
    print(f"EOI publication lag: {eoi_publication_lag} trading day(s)")
    print(f"EOI feature enabled: {eoi_feature_enabled}")

    input_normalizer = input_normalizer_from_checkpoint(checkpoint)
    clusterwise_gate_state: dict[str, Any] | None = None
    routing_method = "knn"
    if args.clusterwise_gate is not None:
        loaded_gate: Any = torch.load(args.clusterwise_gate, map_location="cpu")
        if not isinstance(loaded_gate, dict):
            raise ValueError("--clusterwise-gate must contain a gate state dictionary")
        clusterwise_gate_state = loaded_gate
        routing_method = "linear_gate"
    elif model.config.clusterwise_gate:
        routing_method = "joint_gate"
    prediction_by_method: dict[str, np.ndarray] = {}
    model_output, target, model_cluster_ids, candidate_bounds = model_predictions(
        model,
        builder,
        evaluation_dates,
        args.batch_size,
        device,
        input_normalizer,
        checkpoint.get("clusterwise_state"),
        clusterwise_gate_state,
    )
    prediction_by_method["model"] = model_output
    oracle_cluster_ids: np.ndarray | None = None
    clusterwise_diagnostics: dict[str, float | int | str] | None = None
    if candidate_bounds is not None:
        if model_cluster_ids is None:
            raise RuntimeError("clusterwise candidate bounds require selected clusters")
        training_arguments = checkpoint.get("run_config", {}).get("arguments", {})
        center_weight = float(
            training_arguments.get("clusterwise_center_weight", 1.0)
        )
        half_range_weight = float(
            training_arguments.get("clusterwise_half_range_weight", 1.0)
        )
        oracle_output, oracle_cluster_ids, residuals = clusterwise_oracle_outputs(
            candidate_bounds,
            target,
            center_weight,
            half_range_weight,
        )
        prediction_by_method["clusterwise_oracle"] = oracle_output
        for cluster_index in range(candidate_bounds.shape[1]):
            prediction_by_method[f"clusterwise_expert_{cluster_index}"] = (
                candidate_bounds[:, cluster_index]
            )
        clusterwise_diagnostics = clusterwise_diagnostic_row(
            candidate_bounds,
            target,
            model_cluster_ids,
            oracle_output,
            oracle_cluster_ids,
            residuals,
            routing_method,
        )
    prediction_by_method.update(
        baseline_predictions(
            realized_interval_returns(copper_frame),
            evaluation_dates,
            args.baseline_window,
        )
    )

    close = required_series(copper_frame, "close", "settlement").loc[evaluation_dates].to_numpy(dtype=float)
    predictions = pd.DataFrame(
        {
            "date": evaluation_dates,
            "close": close,
            "actual_low_return": target[:, 0],
            "actual_high_return": target[:, 1],
            "actual_low_price": close * (1.0 + target[:, 0]),
            "actual_high_price": close * (1.0 + target[:, 1]),
        }
    )
    if model_cluster_ids is not None:
        predictions["model_cluster"] = model_cluster_ids
    if oracle_cluster_ids is not None:
        predictions["oracle_cluster"] = oracle_cluster_ids

    summary_rows: list[dict[str, float | int | str]] = []
    for method, method_prediction in prediction_by_method.items():
        summary_rows.append(metric_row(method, method_prediction, target, close))
        add_price_columns(predictions, method, method_prediction)
    summary = pd.DataFrame(summary_rows)

    baseline_name = f"rolling_mean_{args.baseline_window}"
    baseline_mae = float(summary.loc[summary["method"] == baseline_name, "return_mae"].iloc[0])
    summary["mae_improvement_vs_rolling_pct"] = (
        (baseline_mae - summary["return_mae"]) / baseline_mae * 100.0
    )

    display_columns = [
        "method",
        "samples",
        "return_mae_pct",
        "return_rmse_pct",
        "price_mae",
        "order_violation_rate",
        "full_interval_coverage_rate",
        "mae_improvement_vs_rolling_pct",
    ]
    display = summary[display_columns].copy()
    display["order_violation_rate"] *= 100.0
    display["full_interval_coverage_rate"] *= 100.0

    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print("\nEvaluation summary:")
    print(
        display.to_string(
            index=False,
            formatters={
                "return_mae_pct": "{:.4f}".format,
                "return_rmse_pct": "{:.4f}".format,
                "price_mae": "{:.2f}".format,
                "order_violation_rate": "{:.2f}".format,
                "full_interval_coverage_rate": "{:.2f}".format,
                "mae_improvement_vs_rolling_pct": "{:.2f}".format,
            },
        )
    )

    collapse_columns = [
        "method",
        "center_std_ratio",
        "center_correlation",
        "center_spearman",
        "width_std_ratio",
        "width_correlation",
        "low_std_ratio",
        "high_std_ratio",
        "low_correlation",
        "high_correlation",
        "arv_i",
        "theil_u_i",
        "interval_coverage_ratio",
    ]
    collapse_display = summary[collapse_columns].copy()
    collapse_display["interval_coverage_ratio"] *= 100.0
    print("\nCollapse diagnostics:")
    print(
        collapse_display.to_string(
            index=False,
            formatters={
                "center_std_ratio": "{:.4f}".format,
                "center_correlation": "{:.4f}".format,
                "center_spearman": "{:.4f}".format,
                "width_std_ratio": "{:.4f}".format,
                "width_correlation": "{:.4f}".format,
                "low_std_ratio": "{:.4f}".format,
                "high_std_ratio": "{:.4f}".format,
                "low_correlation": "{:.4f}".format,
                "high_correlation": "{:.4f}".format,
                "arv_i": "{:.4f}".format,
                "theil_u_i": "{:.4f}".format,
                "interval_coverage_ratio": "{:.2f}".format,
            },
        )
    )
    print("Rates and return errors are displayed as percentages; price MAE uses the CSV price unit.")

    if clusterwise_diagnostics is not None:
        agreement_key = f"{routing_method}_oracle_agreement_rate"
        return_mae_key = f"{routing_method}_return_mae"
        usage_entropy_key = f"{routing_method}_cluster_usage_entropy"
        print("\nClusterwise gate diagnostics:")
        print(
            f"  {routing_method}/Oracle agreement: "
            f"{clusterwise_diagnostics[agreement_key] * 100.0:.2f}%"
        )
        print(
            f"  {routing_method} MAE / Oracle MAE / gate regret: "
            f"{clusterwise_diagnostics[return_mae_key] * 100.0:.4f}% / "
            f"{clusterwise_diagnostics['oracle_return_mae'] * 100.0:.4f}% / "
            f"{clusterwise_diagnostics['return_mae_gate_regret'] * 100.0:.4f}%"
        )
        print(
            f"  {routing_method} / Oracle normalized usage entropy: "
            f"{clusterwise_diagnostics[usage_entropy_key]:.4f} / "
            f"{clusterwise_diagnostics['oracle_cluster_usage_entropy']:.4f}"
        )
        print(
            "  Mean pairwise expert prediction distance: "
            f"{clusterwise_diagnostics['mean_pairwise_expert_return_distance'] * 100.0:.4f}%"
        )
        print("  Oracle uses realized targets and is diagnostic only, not deployable.")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{args.split}_summary.csv"
    predictions_path = output_dir / f"{args.split}_predictions.csv"
    summary.to_csv(summary_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    print(f"Saved summary to {summary_path}")
    print(f"Saved predictions to {predictions_path}")
    if clusterwise_diagnostics is not None:
        diagnostics_path = output_dir / f"{args.split}_clusterwise_diagnostics.csv"
        pd.DataFrame([clusterwise_diagnostics]).to_csv(diagnostics_path, index=False)
        print(f"Saved Clusterwise diagnostics to {diagnostics_path}")


if __name__ == "__main__":
    main()
