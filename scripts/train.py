"""Train the CNN + three-GAE copper interval predictor."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from copper_prediction.config import (  # noqa: E402
    CNN_FEATURE_DIM,
    CNN_WINDOW,
    CORR_WINDOW,
    default_graph_specs,
)
from copper_prediction.clusterwise import (  # noqa: E402
    build_knn_state,
    gate_logits_cluster_ids,
    initialize_balanced_assignments,
    knn_cluster_ids,
    labels_for_dates,
    repair_empty_clusters,
    residual_assignments,
    select_candidate_bounds,
)
from copper_prediction.dataset import (  # noqa: E402
    CopperCNNSampleBuilder,
    CopperGraphSampleBuilder,
    TorchCopperDataset,
    collate_copper_batch,
    fit_input_normalizer,
)
from copper_prediction.io import load_asset_frames, load_copper_frame  # noqa: E402
from copper_prediction.model import (  # noqa: E402
    CopperIntervalPredictor,
    CopperIntervalPredictorConfig,
    training_loss_components,
)

LOSS_METRIC_KEYS = (
    "total_loss",
    "supervised_loss",
    "mse_loss",
    "volatility_weighted_mse_loss",
    "width_loss",
    "weighted_width_loss",
    "width_dynamics_loss",
    "weighted_width_dynamics_loss",
    "bound_penalty_loss",
    "mean_sample_weight",
    "high_volatility_fraction",
    "reconstruction_loss",
    "market_reconstruction_loss",
    "demand_reconstruction_loss",
    "supply_reconstruction_loss",
    "anti_collapse_loss",
    "weighted_supervised_loss",
    "weighted_reconstruction_loss",
    "weighted_anti_collapse_loss",
    "volatility_auxiliary_loss",
    "weighted_volatility_auxiliary_loss",
    "volatility_auxiliary_accuracy",
    "volatility_auxiliary_positive_rate",
    "clusterwise_center_loss",
    "clusterwise_half_range_loss",
    "clusterwise_objective",
    "clusterwise_gate_loss",
    "weighted_clusterwise_gate_loss",
    "clusterwise_gate_accuracy",
)


def parse_channel_indices(value: str) -> tuple[int, ...]:
    """Parse a comma-separated list of CNN channel indices."""

    try:
        channels = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "channel indices must be comma-separated integers"
        ) from exc
    if not channels:
        raise argparse.ArgumentTypeError("at least one channel index is required")
    return channels


def parse_positive_windows(value: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive temporal windows."""

    try:
        windows = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "temporal windows must be comma-separated integers"
        ) from exc
    if not windows:
        raise argparse.ArgumentTypeError("at least one temporal window is required")
    if any(window < 1 for window in windows):
        raise argparse.ArgumentTypeError("temporal windows must be positive")
    return windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "models")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--center-specialist-lr",
        type=float,
        default=None,
        help="Optional learning rate used only by a directional center specialist.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--train-end-date",
        default=None,
        help="Optional inclusive train cutoff; requires --val-end-date.",
    )
    parser.add_argument(
        "--val-end-date",
        default=None,
        help="Optional inclusive validation cutoff; requires --train-end-date.",
    )
    parser.add_argument("--start-date", default=None, help="Optional first sample date, e.g. 20230302.")
    parser.add_argument("--end-date", default=None, help="Optional last sample date, e.g. 20251117.")
    parser.add_argument("--supervised-weight", type=float, default=1.0)
    parser.add_argument("--bound-penalty-weight", type=float, default=1.0)
    parser.add_argument(
        "--width-loss-weight",
        type=float,
        default=0.0,
        help="Additional loss weight for predicted interval width.",
    )
    parser.add_argument(
        "--width-dynamics-loss-weight",
        type=float,
        default=0.0,
        help="Loss weight for matching centered interval-width dynamics.",
    )
    parser.add_argument(
        "--width-dynamics-epsilon",
        type=float,
        default=1e-8,
        help="Numerical stability constant used by the width-dynamics loss.",
    )
    parser.add_argument(
        "--high-volatility-weight",
        type=float,
        default=0.0,
        help="Additional supervised-loss weight for high-width training targets.",
    )
    parser.add_argument(
        "--volatility-auxiliary-weight",
        type=float,
        default=0.0,
        help="Weight for training-time high-volatility regime classification.",
    )
    parser.add_argument(
        "--volatility-auxiliary-positive-weight",
        type=float,
        default=None,
        help="Positive-class BCE weight; defaults to the balanced training-set ratio.",
    )
    parser.add_argument(
        "--volatility-conditioning",
        action="store_true",
        help="Use auxiliary regime probability to widen or narrow low/high outputs.",
    )
    parser.add_argument(
        "--high-volatility-quantile",
        type=float,
        default=0.67,
        help="Training-width quantile used to define high-volatility samples.",
    )
    parser.add_argument(
        "--high-volatility-warmup-epochs",
        type=int,
        default=0,
        help="Initial epochs trained without high-volatility reweighting.",
    )
    parser.add_argument(
        "--high-volatility-ramp-epochs",
        type=int,
        default=0,
        help="Epochs used to linearly ramp to the configured volatility weight.",
    )
    parser.add_argument("--reconstruction-weight", type=float, default=5e-4)
    parser.add_argument(
        "--anti-collapse-weight",
        type=float,
        default=0.0,
        help="Weight for centered within-batch target-dynamics matching.",
    )
    parser.add_argument(
        "--anti-collapse-epsilon",
        type=float,
        default=1e-8,
        help="Numerical stability constant used by the anti-collapse loss.",
    )
    parser.add_argument(
        "--interval-weight",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--selection-metric",
        choices=[
            "mae",
            "center_mae",
            "half_range_mae",
            "supervised_loss",
            "total_loss",
        ],
        default="mae",
        help="Validation metric used to select best_model.pt.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=12,
        help="Stop after this many epochs without validation improvement; 0 disables.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-6,
        help="Minimum validation-metric decrease counted as an improvement.",
    )
    parser.add_argument(
        "--selection-min-std-ratio",
        type=float,
        default=0.0,
        help="Minimum validation std ratio required by the anti-collapse checkpoint.",
    )
    parser.add_argument(
        "--selection-min-correlation",
        type=float,
        default=-1.0,
        help="Minimum validation bound correlation required by the anti-collapse checkpoint.",
    )
    parser.add_argument("--graph-encoder", choices=["gcn", "gat"], default="gcn")
    parser.add_argument(
        "--cnn-pooling",
        choices=["global_avg", "segmented_max"],
        default="global_avg",
        help="Pool CNN time features globally by mean or in non-overlapping max segments.",
    )
    parser.add_argument(
        "--cnn-pool-size",
        type=int,
        default=5,
        help="Kernel and stride used by --cnn-pooling=segmented_max.",
    )
    parser.add_argument(
        "--cnn-normalization",
        choices=["batch", "none"],
        default="batch",
        help="Normalization layer used after each CNN convolution.",
    )
    parser.add_argument(
        "--input-normalization",
        choices=["none", "cnn", "all"],
        default="none",
        help="Fit per-channel standardization on training dates only.",
    )
    parser.add_argument(
        "--input-normalization-epsilon",
        type=float,
        default=1e-6,
        help="Minimum feature scale used by input standardization.",
    )
    parser.add_argument(
        "--eoi-publication-lag",
        type=int,
        default=1,
        help=(
            "Trading-day delay before LME EOI is available. The default 1 uses "
            "EOI[t-1]/EOI[t-2] for a prediction made at t."
        ),
    )
    parser.add_argument(
        "--disable-eoi-feature",
        action="store_true",
        help=(
            "Set the EOI-change CNN channel to zero while preserving the "
            "10-channel input shape for a strict information ablation."
        ),
    )
    parser.add_argument(
        "--train-shuffle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Shuffle training samples each epoch; validation and test remain chronological.",
    )
    parser.add_argument(
        "--model-variant",
        choices=["hybrid", "cnn_only"],
        default="hybrid",
        help="Use the full CNN+graph model or a strict CNN-only ablation.",
    )
    parser.add_argument(
        "--center-head-mode",
        choices=[
            "fusion_mlp",
            "directional_linear",
            "directional_cnn",
            "paper_shallow_cnn",
        ],
        default="fusion_mlp",
        help=(
            "Use the existing fused MLP center head or a minimal direction-only "
            "linear/CNN center specialist. paper_shallow_cnn reproduces the "
            "paper-style 10-day, 10-channel shallow target-asset branch."
        ),
    )
    parser.add_argument(
        "--center-specialist-channels",
        type=parse_channel_indices,
        default=(0, 1, 2, 3, 4),
        help="Comma-separated CNN direction channels used by a center specialist.",
    )
    parser.add_argument(
        "--center-specialist-hidden-channels",
        type=int,
        default=16,
        help="Convolution channels used by the shallow directional center CNN.",
    )
    parser.add_argument(
        "--center-specialist-kernel-size",
        type=int,
        default=3,
        help="Odd convolution kernel size used by the shallow directional center CNN.",
    )
    parser.add_argument(
        "--paper-center-pooling",
        choices=["max", "avg", "max_min"],
        default="max",
        help=(
            "Temporal pooling used only by paper_shallow_cnn; max reproduces the "
            "paper branch, avg preserves signed regional means, and max_min keeps "
            "both signed extremes."
        ),
    )
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--gat-attention-dropout", type=float, default=0.1)
    parser.add_argument("--fusion-mode", choices=["concat", "branch_attention"], default="concat")
    parser.add_argument("--branch-attention-dim", type=int, default=32)
    parser.add_argument(
        "--prediction-mode",
        choices=["bounds", "center_half", "clusterwise"],
        default="bounds",
        help=(
            "Predict bounds directly, use one global center/half-range head, or use "
            "alternating Clusterwise center/half-range regressions."
        ),
    )
    parser.add_argument(
        "--width-specialist",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Predict half-range with a dedicated volatility-channel CNN branch.",
    )
    parser.add_argument(
        "--width-specialist-channels",
        type=parse_channel_indices,
        default=(4, 5, 6, 7),
        help=(
            "Comma-separated CNN channel indices used by the width specialist; "
            "use 5 for the range-only ablation."
        ),
    )
    parser.add_argument(
        "--width-specialist-hidden-dim",
        type=int,
        default=32,
        help="Hidden width of the dedicated half-range regressor.",
    )
    parser.add_argument(
        "--width-specialist-scale",
        type=float,
        default=0.01,
        help="Output scale applied after the width specialist softplus.",
    )
    parser.add_argument(
        "--width-specialist-multiscale",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use a direct latest-range input plus separate short, medium, and "
            "long temporal encoders in the width specialist."
        ),
    )
    parser.add_argument(
        "--width-specialist-windows",
        type=parse_positive_windows,
        default=(3, 5, 20),
        help=(
            "Comma-separated encoded range windows; the latest one-day range is "
            "always added directly when multiscale mode is enabled."
        ),
    )
    parser.add_argument(
        "--width-specialist-multiscale-fusion",
        choices=["concat", "residual"],
        default="concat",
        help=(
            "Fuse all scales in one regressor or predict a 20-day base plus a "
            "signed 1/3/5-day recent residual."
        ),
    )
    parser.add_argument(
        "--width-state-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Fuse explicit causal range ratios and realized-volatility state "
            "features into the width specialist."
        ),
    )
    parser.add_argument(
        "--width-state-hidden-dim",
        type=int,
        default=16,
        help="Hidden width of the explicit width-state encoder.",
    )
    parser.add_argument("--clusterwise-num-clusters", type=int, default=2)
    parser.add_argument(
        "--clusterwise-fit-epochs",
        type=int,
        default=5,
        help="Neural fitting epochs between cluster reassignment steps.",
    )
    parser.add_argument("--clusterwise-knn-neighbors", type=int, default=5)
    parser.add_argument("--clusterwise-center-weight", type=float, default=1.0)
    parser.add_argument("--clusterwise-half-range-weight", type=float, default=1.0)
    parser.add_argument("--clusterwise-gate-weight", type=float, default=0.0)
    parser.add_argument(
        "--clusterwise-gate-calibration-ratio",
        type=float,
        default=0.2,
        help="Chronological training-tail fraction used to calibrate a binary gate threshold.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable deterministic PyTorch/CUDA algorithms for reproducible experiments.",
    )
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--skip-date-validation", action="store_true")
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Do not evaluate the test split after training; useful for validation-only sweeps.",
    )
    return parser.parse_args()


def set_seed(seed: int, deterministic: bool) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic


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
    candidates: list[pd.Timestamp],
    skip_validation: bool,
) -> list[pd.Timestamp]:
    if skip_validation:
        return candidates

    valid: list[pd.Timestamp] = []
    failures: list[str] = []
    for index, date in enumerate(candidates, start=1):
        try:
            builder.build(date)
        except Exception as exc:  # noqa: BLE001 - report and skip unusable dates
            if len(failures) < 10:
                failures.append(f"{date.date()}: {exc}")
            continue
        valid.append(date)
        if index == 1 or index % 50 == 0 or index == len(candidates):
            print(f"Validated dates: {index}/{len(candidates)}")

    if failures:
        print("Skipped some dates that could not build samples:")
        for failure in failures:
            print(f"  - {failure}")
    return valid


def split_dates(
    dates: list[pd.Timestamp],
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]]:
    if not 0 < train_ratio < 1:
        raise ValueError("--train-ratio must be between 0 and 1")
    if not 0 <= val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1:
        raise ValueError("--train-ratio + --val-ratio must be less than 1")

    n_dates = len(dates)
    train_end = max(1, int(n_dates * train_ratio))
    val_end = max(train_end + 1, int(n_dates * (train_ratio + val_ratio)))
    val_end = min(val_end, n_dates)
    return dates[:train_end], dates[train_end:val_end], dates[val_end:]


def split_dates_by_cutoff(
    dates: list[pd.Timestamp],
    train_end_date: str,
    val_end_date: str,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]]:
    train_end = pd.Timestamp(train_end_date)
    val_end = pd.Timestamp(val_end_date)
    if train_end >= val_end:
        raise ValueError("--train-end-date must be earlier than --val-end-date")
    train_dates = [date for date in dates if date <= train_end]
    val_dates = [date for date in dates if train_end < date <= val_end]
    test_dates = [date for date in dates if date > val_end]
    if not train_dates or not val_dates or not test_dates:
        raise ValueError("date cutoffs must leave non-empty train, val, and test splits")
    return train_dates, val_dates, test_dates


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {"date": batch["date"]}
    for key, value in batch.items():
        if key == "date":
            continue
        moved[key] = value.to(device)
    return moved


def validate_training_args(args: argparse.Namespace) -> None:
    if (args.train_end_date is None) != (args.val_end_date is None):
        raise ValueError(
            "--train-end-date and --val-end-date must be provided together"
        )
    nonnegative_weights = {
        "--supervised-weight": args.supervised_weight,
        "--bound-penalty-weight": args.bound_penalty_weight,
        "--width-loss-weight": args.width_loss_weight,
        "--width-dynamics-loss-weight": args.width_dynamics_loss_weight,
        "--high-volatility-weight": args.high_volatility_weight,
        "--volatility-auxiliary-weight": args.volatility_auxiliary_weight,
        "--reconstruction-weight": args.reconstruction_weight,
        "--anti-collapse-weight": args.anti_collapse_weight,
        "--clusterwise-center-weight": args.clusterwise_center_weight,
        "--clusterwise-half-range-weight": args.clusterwise_half_range_weight,
        "--clusterwise-gate-weight": args.clusterwise_gate_weight,
    }
    for name, value in nonnegative_weights.items():
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.lr <= 0:
        raise ValueError("--lr must be positive")
    if args.center_specialist_lr is not None and args.center_specialist_lr <= 0:
        raise ValueError("--center-specialist-lr must be positive")
    if args.cnn_pool_size < 1:
        raise ValueError("--cnn-pool-size must be at least 1")
    if args.eoi_publication_lag < 0:
        raise ValueError("--eoi-publication-lag must be nonnegative")
    if args.width_state_hidden_dim < 1:
        raise ValueError("--width-state-hidden-dim must be at least 1")
    if len(set(args.width_specialist_channels)) != len(
        args.width_specialist_channels
    ):
        raise ValueError("--width-specialist-channels must not contain duplicates")
    if (
        min(args.width_specialist_channels) < 0
        or max(args.width_specialist_channels) >= CNN_FEATURE_DIM
    ):
        raise ValueError(
            "--width-specialist-channels values must be between "
            f"0 and {CNN_FEATURE_DIM - 1}"
        )
    if args.width_state_features and not args.width_specialist:
        raise ValueError("--width-state-features requires --width-specialist")
    if args.width_specialist_multiscale and not args.width_specialist:
        raise ValueError("--width-specialist-multiscale requires --width-specialist")
    if (
        args.width_specialist_multiscale_fusion == "residual"
        and not args.width_specialist_multiscale
    ):
        raise ValueError(
            "--width-specialist-multiscale-fusion residual requires "
            "--width-specialist-multiscale"
        )
    if tuple(sorted(set(args.width_specialist_windows))) != tuple(
        args.width_specialist_windows
    ):
        raise ValueError(
            "--width-specialist-windows must be unique and strictly increasing"
        )
    if min(args.width_specialist_windows) < 3:
        raise ValueError("--width-specialist-windows values must be at least 3")
    if max(args.width_specialist_windows) > CNN_WINDOW:
        raise ValueError(
            "--width-specialist-windows values must not exceed "
            f"the CNN window ({CNN_WINDOW})"
        )
    if (
        args.width_specialist_multiscale_fusion == "residual"
        and CNN_WINDOW not in args.width_specialist_windows
    ):
        raise ValueError(
            "--width-specialist-multiscale-fusion residual requires "
            f"window {CNN_WINDOW}"
        )
    if args.clusterwise_num_clusters < 2:
        raise ValueError("--clusterwise-num-clusters must be at least 2")
    if args.clusterwise_fit_epochs < 1:
        raise ValueError("--clusterwise-fit-epochs must be at least 1")
    if (
        args.prediction_mode == "clusterwise"
        and args.epochs < args.clusterwise_fit_epochs
    ):
        raise ValueError(
            "--epochs must be at least --clusterwise-fit-epochs in clusterwise mode"
        )
    if args.clusterwise_knn_neighbors < 1:
        raise ValueError("--clusterwise-knn-neighbors must be at least 1")
    if not 0 < args.clusterwise_gate_calibration_ratio < 0.5:
        raise ValueError(
            "--clusterwise-gate-calibration-ratio must be between 0 and 0.5"
        )
    if args.clusterwise_gate_weight > 0 and args.prediction_mode != "clusterwise":
        raise ValueError(
            "--clusterwise-gate-weight requires --prediction-mode=clusterwise"
        )
    if args.early_stopping_patience < 0:
        raise ValueError("--early-stopping-patience must be nonnegative")
    if args.early_stopping_min_delta < 0:
        raise ValueError("--early-stopping-min-delta must be nonnegative")
    if args.anti_collapse_epsilon <= 0:
        raise ValueError("--anti-collapse-epsilon must be positive")
    if args.width_dynamics_epsilon <= 0:
        raise ValueError("--width-dynamics-epsilon must be positive")
    if (
        args.volatility_auxiliary_positive_weight is not None
        and args.volatility_auxiliary_positive_weight <= 0
    ):
        raise ValueError("--volatility-auxiliary-positive-weight must be positive")
    if not 0 < args.high_volatility_quantile < 1:
        raise ValueError("--high-volatility-quantile must be between 0 and 1")
    if args.high_volatility_warmup_epochs < 0:
        raise ValueError("--high-volatility-warmup-epochs must be nonnegative")
    if args.high_volatility_ramp_epochs < 0:
        raise ValueError("--high-volatility-ramp-epochs must be nonnegative")
    if args.selection_min_std_ratio < 0:
        raise ValueError("--selection-min-std-ratio must be nonnegative")
    if not -1 <= args.selection_min_correlation <= 1:
        raise ValueError("--selection-min-correlation must be between -1 and 1")
    if args.model_variant == "cnn_only" and args.reconstruction_weight != 0:
        raise ValueError(
            "--reconstruction-weight must be 0 when --model-variant=cnn_only"
        )
    if len(set(args.center_specialist_channels)) != len(
        args.center_specialist_channels
    ):
        raise ValueError("--center-specialist-channels must not contain duplicates")
    if (
        min(args.center_specialist_channels) < 0
        or max(args.center_specialist_channels) >= CNN_FEATURE_DIM
    ):
        raise ValueError(
            "--center-specialist-channels values must be between "
            f"0 and {CNN_FEATURE_DIM - 1}"
        )
    if args.center_specialist_hidden_channels < 1:
        raise ValueError("--center-specialist-hidden-channels must be positive")
    if (
        args.center_specialist_kernel_size < 1
        or args.center_specialist_kernel_size % 2 == 0
    ):
        raise ValueError("--center-specialist-kernel-size must be a positive odd integer")
    if (
        args.center_head_mode == "paper_shallow_cnn"
        and args.center_specialist_channels != tuple(range(CNN_FEATURE_DIM))
    ):
        raise ValueError(
            "--center-head-mode paper_shallow_cnn requires "
            "--center-specialist-channels 0,1,2,3,4,5,6,7,8,9"
        )
    if (
        args.center_head_mode != "paper_shallow_cnn"
        and args.paper_center_pooling != "max"
    ):
        raise ValueError(
            "--paper-center-pooling applies only to "
            "--center-head-mode paper_shallow_cnn"
        )
    if args.center_head_mode != "fusion_mlp" and (
        args.model_variant != "cnn_only"
        or args.prediction_mode != "bounds"
        or not args.width_specialist
    ):
        raise ValueError(
            "directional center specialists require --model-variant cnn_only, "
            "--prediction-mode bounds, and --width-specialist"
        )
    if (
        args.center_specialist_lr is not None
        and args.center_head_mode == "fusion_mlp"
    ):
        raise ValueError(
            "--center-specialist-lr requires a directional center specialist"
        )
    if args.volatility_conditioning and args.volatility_auxiliary_weight <= 0:
        raise ValueError(
            "--volatility-conditioning requires --volatility-auxiliary-weight > 0"
        )
    if args.prediction_mode == "clusterwise":
        incompatible_weights = {
            "--width-loss-weight": args.width_loss_weight,
            "--width-dynamics-loss-weight": args.width_dynamics_loss_weight,
            "--high-volatility-weight": args.high_volatility_weight,
            "--volatility-auxiliary-weight": args.volatility_auxiliary_weight,
            "--anti-collapse-weight": args.anti_collapse_weight,
        }
        enabled = [name for name, value in incompatible_weights.items() if value != 0]
        if enabled or args.volatility_conditioning:
            incompatible = ", ".join(
                enabled
                + (
                    ["--volatility-conditioning"]
                    if args.volatility_conditioning
                    else []
                )
            )
            raise ValueError(
                "clusterwise mode uses the paper's center/half-range objective; "
                f"disable incompatible options: {incompatible}"
            )


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in vars(args).items():
        values[key] = str(value) if isinstance(value, Path) else value
    return values


def date_range_metadata(dates: list[pd.Timestamp]) -> dict[str, Any]:
    if not dates:
        return {"samples": 0, "start": None, "end": None}
    return {
        "samples": len(dates),
        "start": str(dates[0].date()),
        "end": str(dates[-1].date()),
    }


def save_run_config(path: Path, run_config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def forward_loss(
    model: CopperIntervalPredictor,
    batch: dict[str, Any],
    supervised_weight: float,
    bound_penalty_weight: float,
    reconstruction_weight: float,
    anti_collapse_weight: float,
    anti_collapse_epsilon: float,
    width_loss_weight: float,
    width_dynamics_loss_weight: float,
    width_dynamics_epsilon: float,
    volatility_auxiliary_weight: float,
    volatility_auxiliary_positive_weight: float,
    high_volatility_weight: float,
    high_volatility_threshold: float,
    clusterwise_center_weight: float = 1.0,
    clusterwise_half_range_weight: float = 1.0,
    clusterwise_gate_weight: float = 0.0,
    cluster_assignments: dict[pd.Timestamp, int] | None = None,
    clusterwise_knn_state: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    cluster_ids = (
        labels_for_dates(batch["date"], cluster_assignments, batch["target"].device)
        if cluster_assignments is not None
        else None
    )
    prediction, aux = model(
        cnn_x=batch["cnn_x"],
        market_x=batch.get("market_x"),
        market_adj=batch.get("market_adj"),
        demand_x=batch.get("demand_x"),
        demand_adj=batch.get("demand_adj"),
        supply_x=batch.get("supply_x"),
        supply_adj=batch.get("supply_adj"),
        width_state_x=batch["width_state_x"],
        cluster_id=cluster_ids,
        return_aux=True,
    )
    if (
        model.config.prediction_mode == "clusterwise"
        and cluster_ids is None
    ):
        if model.config.clusterwise_gate:
            if "clusterwise_gate_logits" not in aux:
                raise ValueError("joint Clusterwise gate logits are missing")
            gate_threshold = (
                float(clusterwise_knn_state.get("gate_threshold", 0.5))
                if clusterwise_knn_state is not None
                else 0.5
            )
            cluster_ids = gate_logits_cluster_ids(
                aux["clusterwise_gate_logits"],
                model.config.clusterwise_num_clusters,
                gate_threshold,
            )
        elif clusterwise_knn_state is None:
            raise ValueError("clusterwise evaluation requires a KNN assignment state")
        else:
            cluster_ids = knn_cluster_ids(
                aux["clusterwise_embedding"],
                clusterwise_knn_state,
                model.config.clusterwise_num_clusters,
            )
        prediction = select_candidate_bounds(
            aux["clusterwise_candidate_bounds"], cluster_ids
        )
        aux["clusterwise_selected_cluster"] = cluster_ids
    components = training_loss_components(
        prediction=prediction,
        target=batch["target"],
        aux=aux,
        market_adj=batch.get("market_adj"),
        demand_adj=batch.get("demand_adj"),
        supply_adj=batch.get("supply_adj"),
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
    )
    return components, prediction


def collapse_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float]:
    prediction_np = prediction.numpy()
    target_np = target.numpy()
    sample_count = int(target_np.shape[0])
    standard_deviation_ddof = 1 if sample_count > 1 else 0
    prediction_std = np.std(
        prediction_np,
        axis=0,
        ddof=standard_deviation_ddof,
    )
    target_std = np.std(
        target_np,
        axis=0,
        ddof=standard_deviation_ddof,
    )
    std_ratio = np.divide(
        prediction_std,
        target_std,
        out=np.full(2, np.nan, dtype=float),
        where=target_std > 0,
    )

    correlations: list[float] = []
    for bound_index in range(2):
        if (
            sample_count < 2
            or prediction_std[bound_index] == 0
            or target_std[bound_index] == 0
        ):
            correlations.append(float("nan"))
        else:
            correlations.append(
                float(
                    np.corrcoef(
                        prediction_np[:, bound_index],
                        target_np[:, bound_index],
                    )[0, 1]
                )
            )

    predicted_width = prediction_np[:, 1] - prediction_np[:, 0]
    target_width = target_np[:, 1] - target_np[:, 0]
    predicted_center = prediction_np.mean(axis=1)
    target_center = target_np.mean(axis=1)
    predicted_half_range = 0.5 * predicted_width
    target_half_range = 0.5 * target_width
    center_prediction_std = float(
        np.std(predicted_center, ddof=standard_deviation_ddof)
    )
    center_target_std = float(np.std(target_center, ddof=standard_deviation_ddof))
    center_std_ratio = (
        center_prediction_std / center_target_std
        if center_target_std > 0
        else float("nan")
    )
    center_correlation = (
        float(np.corrcoef(predicted_center, target_center)[0, 1])
        if sample_count > 1 and center_prediction_std > 0 and center_target_std > 0
        else float("nan")
    )
    center_spearman = (
        float(
            pd.Series(predicted_center).corr(
                pd.Series(target_center), method="spearman"
            )
        )
        if sample_count > 1 and center_prediction_std > 0 and center_target_std > 0
        else float("nan")
    )
    width_prediction_std = float(
        np.std(predicted_width, ddof=standard_deviation_ddof)
    )
    width_target_std = float(np.std(target_width, ddof=standard_deviation_ddof))
    width_std_ratio = (
        width_prediction_std / width_target_std
        if width_target_std > 0
        else float("nan")
    )
    width_correlation = (
        float(np.corrcoef(predicted_width, target_width)[0, 1])
        if sample_count > 1 and width_prediction_std > 0 and width_target_std > 0
        else float("nan")
    )

    errors = prediction_np - target_np
    arv_denominator = float(np.square(target_np - target_np.mean(axis=0)).sum())
    arv_i = (
        float(np.square(errors).sum() / arv_denominator)
        if arv_denominator > 0
        else float("nan")
    )
    theil_denominator = float(np.square(np.diff(target_np, axis=0)).sum())
    theil_u_i = (
        float(np.square(errors[1:]).sum() / theil_denominator) ** 0.5
        if theil_denominator > 0
        else float("nan")
    )
    return {
        "low_predicted_std": float(prediction_std[0]),
        "high_predicted_std": float(prediction_std[1]),
        "low_actual_std": float(target_std[0]),
        "high_actual_std": float(target_std[1]),
        "low_std_ratio": float(std_ratio[0]),
        "high_std_ratio": float(std_ratio[1]),
        "low_correlation": correlations[0],
        "high_correlation": correlations[1],
        "center_mae": float(np.abs(predicted_center - target_center).mean()),
        "center_predicted_std": center_prediction_std,
        "center_actual_std": center_target_std,
        "center_std_ratio": center_std_ratio,
        "center_correlation": center_correlation,
        "center_spearman": center_spearman,
        "half_range_mae": float(
            np.abs(predicted_half_range - target_half_range).mean()
        ),
        "width_predicted_std": width_prediction_std,
        "width_actual_std": width_target_std,
        "width_std_ratio": width_std_ratio,
        "width_correlation": width_correlation,
        "arv_i": arv_i,
        "theil_u_i": theil_u_i,
    }


def run_epoch(
    model: CopperIntervalPredictor,
    loader: DataLoader,
    device: torch.device,
    supervised_weight: float,
    bound_penalty_weight: float,
    reconstruction_weight: float,
    anti_collapse_weight: float,
    anti_collapse_epsilon: float,
    width_loss_weight: float,
    width_dynamics_loss_weight: float,
    width_dynamics_epsilon: float,
    volatility_auxiliary_weight: float,
    volatility_auxiliary_positive_weight: float,
    high_volatility_weight: float,
    high_volatility_threshold: float,
    optimizer: torch.optim.Optimizer | None = None,
    clusterwise_center_weight: float = 1.0,
    clusterwise_half_range_weight: float = 1.0,
    clusterwise_gate_weight: float = 0.0,
    cluster_assignments: dict[pd.Timestamp, int] | None = None,
    clusterwise_knn_state: dict[str, Any] | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    metric_totals = {key: 0.0 for key in LOSS_METRIC_KEYS}
    metric_totals.update(
        {
            "mae": 0.0,
            "low_mae": 0.0,
            "high_mae": 0.0,
            "order_violation_rate": 0.0,
        }
    )
    total_count = 0
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        with torch.set_grad_enabled(training):
            components, prediction = forward_loss(
                model,
                batch,
                supervised_weight,
                bound_penalty_weight,
                reconstruction_weight,
                anti_collapse_weight,
                anti_collapse_epsilon,
                width_loss_weight,
                width_dynamics_loss_weight,
                width_dynamics_epsilon,
                volatility_auxiliary_weight,
                volatility_auxiliary_positive_weight,
                high_volatility_weight,
                high_volatility_threshold,
                clusterwise_center_weight,
                clusterwise_half_range_weight,
                clusterwise_gate_weight,
                cluster_assignments,
                clusterwise_knn_state,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                components["total_loss"].backward()
                optimizer.step()

        batch_size = int(batch["target"].shape[0])
        for key in LOSS_METRIC_KEYS:
            metric_totals[key] += float(components[key].detach().cpu()) * batch_size

        absolute_error = torch.abs(prediction.detach() - batch["target"])
        metric_totals["mae"] += float(absolute_error.mean().cpu()) * batch_size
        metric_totals["low_mae"] += float(absolute_error[:, 0].mean().cpu()) * batch_size
        metric_totals["high_mae"] += float(absolute_error[:, 1].mean().cpu()) * batch_size
        metric_totals["order_violation_rate"] += (
            float((prediction.detach()[:, 0] > prediction.detach()[:, 1]).float().mean().cpu())
            * batch_size
        )
        predictions.append(prediction.detach().cpu())
        targets.append(batch["target"].detach().cpu())
        total_count += batch_size

    if total_count == 0:
        return {key: float("nan") for key in metric_totals}
    metrics = {key: value / total_count for key, value in metric_totals.items()}
    metrics.update(collapse_metrics(torch.cat(predictions), torch.cat(targets)))
    return metrics


def collect_clusterwise_outputs(
    model: CopperIntervalPredictor,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Collect all expert predictions for the paper's reassignment step."""

    model.eval()
    dates: list[pd.Timestamp] = []
    targets: list[torch.Tensor] = []
    embeddings: list[torch.Tensor] = []
    centers: list[torch.Tensor] = []
    half_ranges: list[torch.Tensor] = []
    gate_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            _, aux = model(
                cnn_x=batch["cnn_x"],
                market_x=batch.get("market_x"),
                market_adj=batch.get("market_adj"),
                demand_x=batch.get("demand_x"),
                demand_adj=batch.get("demand_adj"),
                supply_x=batch.get("supply_x"),
                supply_adj=batch.get("supply_adj"),
                width_state_x=batch["width_state_x"],
                return_aux=True,
            )
            dates.extend(pd.Timestamp(date) for date in batch["date"])
            targets.append(batch["target"].detach().cpu())
            embeddings.append(aux["clusterwise_embedding"].detach().cpu())
            centers.append(aux["clusterwise_candidate_centers"].detach().cpu())
            half_ranges.append(
                aux["clusterwise_candidate_half_ranges"].detach().cpu()
            )
            if "clusterwise_gate_logits" in aux:
                gate_logits.append(aux["clusterwise_gate_logits"].detach().cpu())
    outputs = {
        "dates": dates,
        "targets": torch.cat(targets),
        "embeddings": torch.cat(embeddings),
        "centers": torch.cat(centers),
        "half_ranges": torch.cat(half_ranges),
    }
    if gate_logits:
        outputs["gate_logits"] = torch.cat(gate_logits)
    return outputs


def calibrate_clusterwise_gate_threshold(
    outputs: dict[str, Any],
    calibration_ratio: float,
    center_weight: float,
    half_range_weight: float,
) -> dict[str, float]:
    """Choose a conservative binary gate threshold on the training-time tail."""

    logits = outputs.get("gate_logits")
    if logits is None:
        return {}
    if logits.ndim != 2 or logits.shape[1] != 2:
        return {"gate_threshold": 0.5}

    sample_count = int(logits.shape[0])
    calibration_start = max(1, int(sample_count * (1.0 - calibration_ratio)))
    probabilities = torch.softmax(logits[calibration_start:], dim=1)[:, 1]
    centers = outputs["centers"][calibration_start:]
    half_ranges = outputs["half_ranges"][calibration_start:]
    targets = outputs["targets"][calibration_start:]
    target_centers = targets.mean(dim=1, keepdim=True)
    target_half_ranges = 0.5 * (targets[:, 1] - targets[:, 0]).unsqueeze(1)
    residuals = center_weight * (centers - target_centers).pow(2)
    residuals += half_range_weight * (half_ranges - target_half_ranges).pow(2)
    oracle_labels = residuals.argmin(dim=1)
    sample_indices = torch.arange(probabilities.numel())

    best_threshold = 1.0
    best_objective = float("inf")
    best_labels = torch.zeros_like(oracle_labels)
    for threshold in torch.linspace(0.0, 1.0, 101):
        labels = (probabilities >= threshold).long()
        objective = float(residuals[sample_indices, labels].mean())
        threshold_value = float(threshold)
        if objective < best_objective - 1e-12 or (
            abs(objective - best_objective) <= 1e-12
            and threshold_value > best_threshold
        ):
            best_threshold = threshold_value
            best_objective = objective
            best_labels = labels

    return {
        "gate_threshold": best_threshold,
        "gate_calibration_samples": float(probabilities.numel()),
        "gate_calibration_objective": best_objective,
        "gate_calibration_expert_1_fraction": float(best_labels.float().mean()),
        "gate_calibration_oracle_expert_1_fraction": float(
            oracle_labels.float().mean()
        ),
        "gate_calibration_oracle_agreement": float(
            (best_labels == oracle_labels).float().mean()
        ),
    }


def update_clusterwise_assignments(
    outputs: dict[str, Any],
    previous: dict[pd.Timestamp, int],
    num_clusters: int,
) -> tuple[dict[pd.Timestamp, int], dict[str, float | int | bool]]:
    """Apply the minimum center-plus-half-range residual assignment rule."""

    labels, residuals = residual_assignments(
        outputs["centers"], outputs["half_ranges"], outputs["targets"]
    )
    labels = repair_empty_clusters(residuals, labels, num_clusters)
    old_labels = labels_for_dates(outputs["dates"], previous)
    changed = int((labels != old_labels).sum())
    sample_indices = torch.arange(labels.numel())
    objective = float(residuals[sample_indices, labels].sum())
    assignments = {
        pd.Timestamp(date): int(label)
        for date, label in zip(outputs["dates"], labels.tolist(), strict=True)
    }
    sizes = torch.bincount(labels, minlength=num_clusters)
    metadata: dict[str, float | int | bool] = {
        "changed_samples": changed,
        "changed_fraction": changed / max(1, labels.numel()),
        "objective_sse": objective,
        "converged": changed == 0,
    }
    for cluster_index, size in enumerate(sizes.tolist()):
        metadata[f"cluster_{cluster_index}_size"] = int(size)
    return assignments, metadata


def make_clusterwise_state(
    outputs: dict[str, Any],
    assignments: dict[pd.Timestamp, int],
    neighbors: int,
    metadata: dict[str, float | int | bool],
) -> dict[str, Any]:
    labels = labels_for_dates(outputs["dates"], assignments)
    state: dict[str, Any] = build_knn_state(
        outputs["embeddings"], labels, neighbors
    )
    state.update(metadata)
    state["assignment_dates"] = [str(date.date()) for date in outputs["dates"]]
    state["assignment_labels"] = labels
    return state


def save_checkpoint(
    path: Path,
    model: CopperIntervalPredictor,
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    selection_metric: str,
    selection_value: float,
    run_config: dict[str, Any],
    test_metrics: dict[str, float] | None = None,
    clusterwise_state: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(model.config),
            "epoch": epoch,
            "train_loss": train_metrics["total_loss"],
            "val_loss": val_metrics["total_loss"],
            "test_loss": None if test_metrics is None else test_metrics["total_loss"],
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "selection_metric": selection_metric,
            "selection_value": selection_value,
            "run_config": run_config,
            "uses_graph_data": bool(run_config.get("uses_graph_data", True)),
            "input_normalization": run_config.get("input_normalization"),
            "clusterwise_state": clusterwise_state,
        },
        path,
    )


def history_row(
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    selection_metric: str,
    selection_value: float,
    improved: bool,
    constraint_feasible: bool,
    feasible_improved: bool,
) -> dict[str, float | int | bool | str]:
    row: dict[str, float | int | bool | str] = {
        "epoch": epoch,
        "selection_metric": selection_metric,
        "selection_value": selection_value,
        "is_best": improved,
        "is_constraint_feasible": constraint_feasible,
        "is_best_feasible": feasible_improved,
    }
    for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
        for key, value in metrics.items():
            row[f"{prefix}_{key}"] = value
    return row


def format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"total={metrics['total_loss']:.6f} "
        f"supervised={metrics['supervised_loss']:.6f} "
        f"mse={metrics['mse_loss']:.6f} "
        f"weighted_mse={metrics['volatility_weighted_mse_loss']:.6f} "
        f"width={metrics['width_loss']:.6f} "
        f"weighted_width={metrics['weighted_width_loss']:.6f} "
        f"width_dynamics={metrics['width_dynamics_loss']:.6f} "
        f"weighted_width_dynamics={metrics['weighted_width_dynamics_loss']:.6f} "
        f"bound={metrics['bound_penalty_loss']:.6f} "
        f"cluster_center={metrics['clusterwise_center_loss']:.6f} "
        f"cluster_half_range={metrics['clusterwise_half_range_loss']:.6f} "
        f"cluster_gate={metrics['clusterwise_gate_loss']:.6f} "
        f"weighted_cluster_gate={metrics['weighted_clusterwise_gate_loss']:.6f} "
        f"cluster_gate_accuracy={metrics['clusterwise_gate_accuracy']:.3f} "
        f"center_mae={metrics['center_mae']:.6f} "
        f"center_std_ratio={metrics['center_std_ratio']:.3f} "
        f"center_corr={metrics['center_correlation']:.3f} "
        f"center_spearman={metrics['center_spearman']:.3f} "
        f"half_range_mae={metrics['half_range_mae']:.6f} "
        f"width_std_ratio={metrics['width_std_ratio']:.3f} "
        f"width_corr={metrics['width_correlation']:.3f} "
        f"recon={metrics['reconstruction_loss']:.6f} "
        f"weighted_recon={metrics['weighted_reconstruction_loss']:.6f} "
        f"anti_collapse={metrics['anti_collapse_loss']:.6f} "
        f"weighted_anti_collapse={metrics['weighted_anti_collapse_loss']:.6f} "
        f"volatility_aux={metrics['volatility_auxiliary_loss']:.6f} "
        f"weighted_volatility_aux={metrics['weighted_volatility_auxiliary_loss']:.6f} "
        f"volatility_aux_accuracy={metrics['volatility_auxiliary_accuracy']:.3f} "
        f"volatility_aux_positive_rate={metrics['volatility_auxiliary_positive_rate']:.3f} "
        f"sample_weight={metrics['mean_sample_weight']:.3f} "
        f"high_fraction={metrics['high_volatility_fraction']:.3f} "
        f"recon_market={metrics['market_reconstruction_loss']:.6f} "
        f"recon_demand={metrics['demand_reconstruction_loss']:.6f} "
        f"recon_supply={metrics['supply_reconstruction_loss']:.6f} "
        f"mae={metrics['mae']:.6f} "
        f"low_mae={metrics['low_mae']:.6f} "
        f"high_mae={metrics['high_mae']:.6f} "
        f"order_violation={metrics['order_violation_rate']:.4%} "
        f"std_ratio=({metrics['low_std_ratio']:.3f},{metrics['high_std_ratio']:.3f}) "
        f"corr=({metrics['low_correlation']:.3f},{metrics['high_correlation']:.3f}) "
        f"arv={metrics['arv_i']:.3f}"
    )


def collapse_constraints_met(
    metrics: dict[str, float],
    minimum_std_ratio: float,
    minimum_correlation: float,
) -> bool:
    values = (
        metrics["low_std_ratio"],
        metrics["high_std_ratio"],
        metrics["low_correlation"],
        metrics["high_correlation"],
    )
    return bool(
        all(np.isfinite(value) for value in values)
        and metrics["low_std_ratio"] >= minimum_std_ratio
        and metrics["high_std_ratio"] >= minimum_std_ratio
        and metrics["low_correlation"] >= minimum_correlation
        and metrics["high_correlation"] >= minimum_correlation
    )


def scheduled_high_volatility_weight(
    target_weight: float,
    epoch: int,
    warmup_epochs: int,
    ramp_epochs: int,
) -> float:
    if target_weight == 0 or epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs == 0:
        return target_weight
    progress = min(1.0, (epoch - warmup_epochs) / ramp_epochs)
    return target_weight * progress


def main() -> None:
    args = parse_args()
    if args.interval_weight is not None:
        print(
            "Warning: --interval-weight is deprecated; treating it as "
            "--bound-penalty-weight."
        )
        args.bound_penalty_weight = args.interval_weight
    validate_training_args(args)
    set_seed(args.seed, args.deterministic)
    device = choose_device(args.device)

    print(f"Loading data from {args.raw_dir}")
    uses_graph_data = args.model_variant != "cnn_only"
    if uses_graph_data:
        graph_specs = default_graph_specs()
        asset_frames = load_asset_frames(args.raw_dir, graph_specs, args.manifest)
        copper_frame = asset_frames["LME Copper"]
        builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder = (
            CopperGraphSampleBuilder(
                copper_frame,
                asset_frames,
                graph_specs,
                eoi_publication_lag=args.eoi_publication_lag,
                eoi_feature_enabled=not args.disable_eoi_feature,
            )
        )
    else:
        copper_frame = load_copper_frame(args.raw_dir, args.manifest)
        builder = CopperCNNSampleBuilder(
            copper_frame,
            eoi_publication_lag=args.eoi_publication_lag,
            eoi_feature_enabled=not args.disable_eoi_feature,
        )

    dates = candidate_dates(copper_frame, uses_graph_data)
    dates = filter_date_range(dates, args.start_date, args.end_date)
    if args.limit_samples is not None:
        dates = dates[: args.limit_samples]
    if dates:
        print(f"Candidate sample dates: {len(dates)} ({dates[0].date()} -> {dates[-1].date()})")
    dates = valid_dates(builder, dates, args.skip_date_validation)
    if len(dates) < 10:
        raise ValueError(f"not enough valid samples to train: {len(dates)}")

    if args.train_end_date is not None and args.val_end_date is not None:
        train_dates, val_dates, test_dates = split_dates_by_cutoff(
            dates,
            args.train_end_date,
            args.val_end_date,
        )
    else:
        train_dates, val_dates, test_dates = split_dates(
            dates,
            args.train_ratio,
            args.val_ratio,
        )
    if (
        args.prediction_mode == "clusterwise"
        and args.clusterwise_num_clusters > len(train_dates)
    ):
        raise ValueError("--clusterwise-num-clusters exceeds the training sample count")
    train_widths = np.asarray(
        [
            float(np.diff(builder.build(date).target)[0])
            for date in train_dates
        ],
        dtype=float,
    )
    high_volatility_threshold = float(
        np.quantile(train_widths, args.high_volatility_quantile)
    )
    train_high_volatility_fraction = float(
        np.mean(train_widths >= high_volatility_threshold)
    )
    if args.volatility_auxiliary_positive_weight is None:
        volatility_auxiliary_positive_weight = (
            (1.0 - train_high_volatility_fraction)
            / max(train_high_volatility_fraction, np.finfo(float).eps)
        )
    else:
        volatility_auxiliary_positive_weight = (
            args.volatility_auxiliary_positive_weight
        )
    print(f"Valid samples: {len(dates)}")
    print(f"Train/val/test: {len(train_dates)}/{len(val_dates)}/{len(test_dates)}")
    print(f"Device: {device}")
    print(f"EOI publication lag: {args.eoi_publication_lag} trading day(s)")
    print(f"EOI feature enabled: {not args.disable_eoi_feature}")

    input_normalizer = fit_input_normalizer(
        builder,
        train_dates,
        args.input_normalization,
        args.input_normalization_epsilon,
    )

    train_loader = DataLoader(
        TorchCopperDataset(builder, train_dates, input_normalizer),
        batch_size=args.batch_size,
        shuffle=args.train_shuffle,
        collate_fn=collate_copper_batch,
    )
    val_loader = DataLoader(
        TorchCopperDataset(builder, val_dates, input_normalizer),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_copper_batch,
    )
    test_loader = DataLoader(
        TorchCopperDataset(builder, test_dates, input_normalizer),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_copper_batch,
    )

    model_config = CopperIntervalPredictorConfig(
        cnn_pooling=args.cnn_pooling,
        cnn_pool_size=args.cnn_pool_size,
        cnn_normalization=args.cnn_normalization,
        model_variant=args.model_variant,
        center_head_mode=args.center_head_mode,
        center_specialist_channels=args.center_specialist_channels,
        center_specialist_hidden_channels=args.center_specialist_hidden_channels,
        center_specialist_kernel_size=args.center_specialist_kernel_size,
        paper_center_pooling=args.paper_center_pooling,
        graph_encoder=args.graph_encoder,
        gat_heads=args.gat_heads,
        gat_attention_dropout=args.gat_attention_dropout,
        fusion_mode=args.fusion_mode,
        branch_attention_dim=args.branch_attention_dim,
        volatility_auxiliary=args.volatility_auxiliary_weight > 0,
        volatility_conditioning=args.volatility_conditioning,
        prediction_mode=args.prediction_mode,
        width_specialist=args.width_specialist,
        width_specialist_channels=args.width_specialist_channels,
        width_specialist_hidden_dim=args.width_specialist_hidden_dim,
        width_specialist_scale=args.width_specialist_scale,
        width_specialist_multiscale=args.width_specialist_multiscale,
        width_specialist_windows=args.width_specialist_windows,
        width_specialist_multiscale_fusion=(
            args.width_specialist_multiscale_fusion
        ),
        width_state_features=args.width_state_features,
        width_state_hidden_dim=args.width_state_hidden_dim,
        clusterwise_num_clusters=args.clusterwise_num_clusters,
        clusterwise_gate=args.clusterwise_gate_weight > 0,
    )
    model = CopperIntervalPredictor(model_config).to(device)
    if args.center_specialist_lr is None:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    else:
        if model.center_specialist is None:
            raise RuntimeError("center specialist learning rate requires a specialist")
        center_parameters = list(model.center_specialist.parameters())
        center_parameter_ids = {id(parameter) for parameter in center_parameters}
        shared_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in center_parameter_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": shared_parameters, "lr": args.lr},
                {"params": center_parameters, "lr": args.center_specialist_lr},
            ],
            weight_decay=args.weight_decay,
        )
    selection_metric_name = f"val_{args.selection_metric}"
    anti_collapse_selection_enabled = (
        args.selection_min_std_ratio > 0
        or args.selection_min_correlation > -1
    )
    run_config = {
        "arguments": serializable_args(args),
        "model_config": asdict(model.config),
        "device": str(device),
        "uses_graph_data": uses_graph_data,
        "data_source": "full_graphs" if uses_graph_data else "copper_only",
        "feature_timing": {
            "eoi_publication_lag_trading_days": args.eoi_publication_lag,
            "eoi_feature_enabled": not args.disable_eoi_feature,
            "oi_change_at_prediction_date_t": (
                "log(EOI[t-lag] / EOI[t-lag-1])"
            ),
            "availability_basis": "LME EOI is published on T+1",
        },
        "input_normalization": (
            None if input_normalizer is None else input_normalizer.to_dict()
        ),
        "data_split": {
            "all": date_range_metadata(dates),
            "train": date_range_metadata(train_dates),
            "val": date_range_metadata(val_dates),
            "test": date_range_metadata(test_dates),
        },
        "selection_metric": selection_metric_name,
        "anti_collapse_selection": {
            "enabled": anti_collapse_selection_enabled,
            "minimum_std_ratio": args.selection_min_std_ratio,
            "minimum_correlation": args.selection_min_correlation,
        },
        "high_volatility_weighting": {
            "additional_weight": args.high_volatility_weight,
            "training_width_quantile": args.high_volatility_quantile,
            "training_width_threshold": high_volatility_threshold,
            "training_high_volatility_fraction": train_high_volatility_fraction,
            "warmup_epochs": args.high_volatility_warmup_epochs,
            "ramp_epochs": args.high_volatility_ramp_epochs,
        },
        "volatility_auxiliary": {
            "enabled": args.volatility_auxiliary_weight > 0,
            "loss_weight": args.volatility_auxiliary_weight,
            "positive_weight": volatility_auxiliary_positive_weight,
            "conditioning": args.volatility_conditioning,
        },
        "clusterwise": {
            "enabled": args.prediction_mode == "clusterwise",
            "algorithm": "alternating_center_half_range_residual_assignment",
            "num_clusters": args.clusterwise_num_clusters,
            "fit_epochs_per_assignment": args.clusterwise_fit_epochs,
            "knn_neighbors": args.clusterwise_knn_neighbors,
            "gate_loss_weight": args.clusterwise_gate_weight,
            "gate_calibration_ratio": args.clusterwise_gate_calibration_ratio,
            "out_of_sample_assignment": (
                "joint_gate_with_training_tail_threshold"
                if args.clusterwise_gate_weight > 0
                else "knn_on_standardized_fused_embeddings"
            ),
        },
        "global_center_half": {
            "enabled": args.prediction_mode == "center_half",
            "center_weight": args.clusterwise_center_weight,
            "half_range_weight": args.clusterwise_half_range_weight,
            "half_range_transform": "softplus_plus_epsilon",
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(args.output_dir / "training_config.json", run_config)
    history: list[dict[str, float | int | bool | str]] = []
    history_path = args.output_dir / "training_history.csv"
    best_selection_value = float("inf")
    best_feasible_selection_value = float("inf")
    best_epoch = 0
    best_feasible_epoch = 0
    epochs_without_improvement = 0
    cluster_assignments: dict[pd.Timestamp, int] | None = None
    clusterwise_state: dict[str, Any] | None = None
    clusterwise_converged = False
    clusterwise_iteration = 0
    if args.prediction_mode == "clusterwise":
        cluster_assignments = initialize_balanced_assignments(
            train_dates, args.clusterwise_num_clusters, args.seed
        )

    print(
        "Loss weights: "
        f"supervised={args.supervised_weight:g} "
        f"bound_penalty={args.bound_penalty_weight:g} "
        f"width={args.width_loss_weight:g} "
        f"width_dynamics={args.width_dynamics_loss_weight:g} "
        f"volatility_auxiliary={args.volatility_auxiliary_weight:g} "
        f"reconstruction={args.reconstruction_weight:g} "
        f"anti_collapse={args.anti_collapse_weight:g} "
        f"clusterwise_gate={args.clusterwise_gate_weight:g}"
    )
    print(
        "High-volatility weighting: "
        f"additional_weight={args.high_volatility_weight:g} "
        f"quantile={args.high_volatility_quantile:g} "
        f"width_threshold={high_volatility_threshold:.6f} "
        f"train_fraction={train_high_volatility_fraction:.2%} "
        f"aux_positive_weight={volatility_auxiliary_positive_weight:.4f} "
        f"warmup_epochs={args.high_volatility_warmup_epochs} "
        f"ramp_epochs={args.high_volatility_ramp_epochs}"
    )
    print(f"Model variant: {args.model_variant}")
    if args.center_head_mode == "paper_shallow_cnn":
        print(
            "Center head: "
            f"mode={args.center_head_mode} "
            f"channels={args.center_specialist_channels} "
            "window=10 conv_channels=10 kernel_size=5 pool_size=5 "
            f"pooling={args.paper_center_pooling} "
            f"mlp={'40' if args.paper_center_pooling == 'max_min' else '20'},4,128,1"
        )
    else:
        print(
            "Center head: "
            f"mode={args.center_head_mode} "
            f"channels={args.center_specialist_channels} "
            f"hidden_channels={args.center_specialist_hidden_channels} "
            f"kernel_size={args.center_specialist_kernel_size}"
        )
    print(
        "CNN pooling: "
        f"mode={args.cnn_pooling} pool_size={args.cnn_pool_size}"
    )
    print(
        "Input processing: "
        f"normalization={args.input_normalization} "
        f"cnn_normalization={args.cnn_normalization} "
        f"train_shuffle={args.train_shuffle}"
    )
    print(f"Prediction mode: {args.prediction_mode}")
    print(
        "Width specialist: "
        f"enabled={args.width_specialist} "
        f"channels={args.width_specialist_channels} "
        f"hidden_dim={args.width_specialist_hidden_dim} "
        f"scale={args.width_specialist_scale:g} "
        f"multiscale={args.width_specialist_multiscale} "
        f"windows={args.width_specialist_windows} "
        f"multiscale_fusion={args.width_specialist_multiscale_fusion} "
        f"state_features={args.width_state_features} "
        f"state_hidden_dim={args.width_state_hidden_dim}"
    )
    if args.prediction_mode == "clusterwise":
        print(
            "Clusterwise regression: "
            f"clusters={args.clusterwise_num_clusters} "
            f"fit_epochs={args.clusterwise_fit_epochs} "
            f"knn_neighbors={args.clusterwise_knn_neighbors} "
            f"center_weight={args.clusterwise_center_weight:g} "
            f"half_range_weight={args.clusterwise_half_range_weight:g} "
            f"gate_weight={args.clusterwise_gate_weight:g}"
        )
    elif args.prediction_mode == "center_half":
        print(
            "Global center/half-range regression: "
            f"center_weight={args.clusterwise_center_weight:g} "
            f"half_range_weight={args.clusterwise_half_range_weight:g}"
        )
    print(f"Volatility conditioning: {args.volatility_conditioning}")
    print(f"Best-checkpoint metric: {selection_metric_name}")
    print(f"Deterministic training: {args.deterministic}")
    if anti_collapse_selection_enabled:
        print(
            "Anti-collapse checkpoint constraints: "
            f"min_std_ratio={args.selection_min_std_ratio:g} "
            f"min_correlation={args.selection_min_correlation:g}"
        )
    else:
        print("Anti-collapse checkpoint constraints: disabled")
    if args.early_stopping_patience > 0:
        print(
            "Early stopping: "
            f"patience={args.early_stopping_patience} "
            f"min_delta={args.early_stopping_min_delta:g}"
        )
    else:
        print("Early stopping: disabled")

    for epoch in range(1, args.epochs + 1):
        effective_high_volatility_weight = scheduled_high_volatility_weight(
            args.high_volatility_weight,
            epoch,
            args.high_volatility_warmup_epochs,
            args.high_volatility_ramp_epochs,
        )
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            args.supervised_weight,
            args.bound_penalty_weight,
            args.reconstruction_weight,
            args.anti_collapse_weight,
            args.anti_collapse_epsilon,
            args.width_loss_weight,
            args.width_dynamics_loss_weight,
            args.width_dynamics_epsilon,
            args.volatility_auxiliary_weight,
            volatility_auxiliary_positive_weight,
            effective_high_volatility_weight,
            high_volatility_threshold,
            optimizer,
            clusterwise_center_weight=args.clusterwise_center_weight,
            clusterwise_half_range_weight=args.clusterwise_half_range_weight,
            clusterwise_gate_weight=args.clusterwise_gate_weight,
            cluster_assignments=cluster_assignments,
        )
        clusterwise_metadata: dict[str, float | int | bool] = {}
        if cluster_assignments is not None:
            clusterwise_outputs = collect_clusterwise_outputs(model, train_loader, device)
            should_reassign = (
                epoch % args.clusterwise_fit_epochs == 0
                and not clusterwise_converged
            )
            if should_reassign:
                cluster_assignments, clusterwise_metadata = update_clusterwise_assignments(
                    clusterwise_outputs,
                    cluster_assignments,
                    args.clusterwise_num_clusters,
                )
                clusterwise_iteration += 1
                clusterwise_converged = bool(clusterwise_metadata["converged"])
            else:
                current_labels = labels_for_dates(
                    clusterwise_outputs["dates"], cluster_assignments
                )
                clusterwise_metadata = {
                    "changed_samples": 0,
                    "changed_fraction": 0.0,
                    "objective_sse": float("nan"),
                    "converged": clusterwise_converged,
                }
                sizes = torch.bincount(
                    current_labels, minlength=args.clusterwise_num_clusters
                )
                for cluster_index, size in enumerate(sizes.tolist()):
                    clusterwise_metadata[f"cluster_{cluster_index}_size"] = int(size)
            clusterwise_metadata["iteration"] = clusterwise_iteration
            clusterwise_state = make_clusterwise_state(
                clusterwise_outputs,
                cluster_assignments,
                args.clusterwise_knn_neighbors,
                clusterwise_metadata,
            )
            if args.clusterwise_gate_weight > 0:
                gate_metadata = calibrate_clusterwise_gate_threshold(
                    clusterwise_outputs,
                    args.clusterwise_gate_calibration_ratio,
                    args.clusterwise_center_weight,
                    args.clusterwise_half_range_weight,
                )
                clusterwise_metadata.update(gate_metadata)
                clusterwise_state.update(gate_metadata)
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                args.supervised_weight,
                args.bound_penalty_weight,
                args.reconstruction_weight,
                args.anti_collapse_weight,
                args.anti_collapse_epsilon,
                args.width_loss_weight,
                args.width_dynamics_loss_weight,
                args.width_dynamics_epsilon,
                args.volatility_auxiliary_weight,
                volatility_auxiliary_positive_weight,
                effective_high_volatility_weight,
                high_volatility_threshold,
                clusterwise_center_weight=args.clusterwise_center_weight,
                clusterwise_half_range_weight=args.clusterwise_half_range_weight,
                clusterwise_gate_weight=args.clusterwise_gate_weight,
                clusterwise_knn_state=clusterwise_state,
            )
        train_metrics["high_volatility_effective_weight"] = (
            effective_high_volatility_weight
        )
        val_metrics["high_volatility_effective_weight"] = (
            effective_high_volatility_weight
        )
        for key, value in clusterwise_metadata.items():
            train_metrics[f"clusterwise_assignment_{key}"] = float(value)

        selection_value = val_metrics[args.selection_metric]
        if not np.isfinite(selection_value):
            raise RuntimeError(
                f"{selection_metric_name} is not finite at epoch {epoch}: "
                f"{selection_value}"
            )
        selection_eligible = (
            cluster_assignments is None or clusterwise_iteration > 0
        )
        improved = selection_eligible and selection_value < (
            best_selection_value - args.early_stopping_min_delta
        )
        constraint_feasible = (
            anti_collapse_selection_enabled
            and collapse_constraints_met(
                val_metrics,
                args.selection_min_std_ratio,
                args.selection_min_correlation,
            )
        )
        feasible_improved = (
            selection_eligible
            and constraint_feasible
            and selection_value
            < best_feasible_selection_value - args.early_stopping_min_delta
        )
        history.append(
            history_row(
                epoch,
                train_metrics,
                val_metrics,
                selection_metric_name,
                selection_value,
                improved,
                constraint_feasible,
                feasible_improved,
            )
        )
        pd.DataFrame(history).to_csv(history_path, index=False)

        save_checkpoint(
            args.output_dir / "last_model.pt",
            model,
            epoch,
            train_metrics,
            val_metrics,
            selection_metric_name,
            selection_value,
            run_config,
            clusterwise_state=clusterwise_state,
        )
        if improved:
            best_selection_value = selection_value
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                args.output_dir / "best_model.pt",
                model,
                epoch,
                train_metrics,
                val_metrics,
                selection_metric_name,
                selection_value,
                run_config,
                clusterwise_state=clusterwise_state,
            )
        elif selection_eligible:
            epochs_without_improvement += 1

        if feasible_improved:
            best_feasible_selection_value = selection_value
            best_feasible_epoch = epoch
            save_checkpoint(
                args.output_dir / "best_anti_collapse_model.pt",
                model,
                epoch,
                train_metrics,
                val_metrics,
                selection_metric_name,
                selection_value,
                run_config,
                clusterwise_state=clusterwise_state,
            )

        print(
            f"epoch={epoch:03d} best={improved} "
            f"constraint_feasible={constraint_feasible} "
            f"best_feasible={feasible_improved} "
            f"high_volatility_weight={effective_high_volatility_weight:.4f}"
        )
        print(f"  train {format_metrics(train_metrics)}")
        print(f"  val   {format_metrics(val_metrics)}")
        if clusterwise_metadata:
            sizes_text = ",".join(
                str(clusterwise_metadata[f"cluster_{index}_size"])
                for index in range(args.clusterwise_num_clusters)
            )
            print(
                "  clusterwise "
                f"iteration={clusterwise_iteration} "
                f"changed={int(clusterwise_metadata['changed_samples'])} "
                f"objective={float(clusterwise_metadata['objective_sse']):.6f} "
                f"sizes=({sizes_text}) "
                f"converged={clusterwise_converged}"
            )
            if "gate_threshold" in clusterwise_metadata:
                print(
                    "  clusterwise_gate "
                    f"threshold={float(clusterwise_metadata['gate_threshold']):.2f} "
                    "calibration_expert_1_fraction="
                    f"{float(clusterwise_metadata['gate_calibration_expert_1_fraction']):.2%} "
                    "calibration_oracle_agreement="
                    f"{float(clusterwise_metadata['gate_calibration_oracle_agreement']):.2%}"
                )
        print(
            f"  selection {selection_metric_name}={selection_value:.6f} "
            f"best_epoch={best_epoch:03d} best_value={best_selection_value:.6f} "
            f"best_feasible_epoch={best_feasible_epoch:03d} "
            f"best_feasible_value={best_feasible_selection_value:.6f}"
        )

        if cluster_assignments is not None and clusterwise_converged:
            print(
                f"Clusterwise assignments converged at iteration "
                f"{clusterwise_iteration}; stopping alternating optimization."
            )
            break

        if (
            args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                f"Early stopping at epoch {epoch}: "
                f"{selection_metric_name} did not improve by at least "
                f"{args.early_stopping_min_delta:g} for "
                f"{args.early_stopping_patience} epochs."
            )
            break

    if test_dates and not args.skip_test_evaluation:
        checkpoint = torch.load(args.output_dir / "best_model.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        with torch.no_grad():
            test_metrics = run_epoch(
                model,
                test_loader,
                device,
                args.supervised_weight,
                args.bound_penalty_weight,
                args.reconstruction_weight,
                args.anti_collapse_weight,
                args.anti_collapse_epsilon,
                args.width_loss_weight,
                args.width_dynamics_loss_weight,
                args.width_dynamics_epsilon,
                args.volatility_auxiliary_weight,
                volatility_auxiliary_positive_weight,
                args.high_volatility_weight,
                high_volatility_threshold,
                clusterwise_center_weight=args.clusterwise_center_weight,
                clusterwise_half_range_weight=args.clusterwise_half_range_weight,
                clusterwise_gate_weight=args.clusterwise_gate_weight,
                clusterwise_knn_state=checkpoint.get("clusterwise_state"),
            )
        print(f"best_epoch={int(checkpoint['epoch']):03d}")
        print(f"  test  {format_metrics(test_metrics)}")
        save_checkpoint(
            args.output_dir / "best_model.pt",
            model,
            int(checkpoint["epoch"]),
            checkpoint["train_metrics"],
            checkpoint["val_metrics"],
            str(checkpoint["selection_metric"]),
            float(checkpoint["selection_value"]),
            run_config,
            test_metrics=test_metrics,
            clusterwise_state=checkpoint.get("clusterwise_state"),
        )
    elif test_dates:
        print("Skipped test evaluation; use scripts/evaluate.py after selecting the final configuration.")

    if anti_collapse_selection_enabled and best_feasible_epoch == 0:
        print("No epoch satisfied the anti-collapse checkpoint constraints.")
    elif anti_collapse_selection_enabled:
        print(
            "Saved anti-collapse checkpoint: "
            f"epoch={best_feasible_epoch} "
            f"value={best_feasible_selection_value:.6f} "
            f"path={args.output_dir / 'best_anti_collapse_model.pt'}"
        )

    print(f"Saved run config to {args.output_dir / 'training_config.json'}")
    print(f"Saved training history to {history_path}")


if __name__ == "__main__":
    main()
