"""Refit the five-penalty Ridge and score next-day half-width against the 20-day mean."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "outputs/experiments/width_quantile_20261018"
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
WIDTH_FLOOR = 1e-6


def fit_ridge(ranges, width, train, validation, evaluation):
    """Standardize each lag on T, select a penalty on V, then predict E."""
    mean = ranges[train].mean(axis=0)
    std = np.maximum(ranges[train].std(axis=0), 1e-6)
    standardized = (ranges - mean) / std
    train_x = standardized[train]
    intercept = width[train].mean()
    gram = train_x.T @ train_x
    rhs = train_x.T @ (width[train] - intercept)
    identity = np.eye(train_x.shape[1])
    candidates = []
    for alpha in PENALTIES:
        coef = np.linalg.solve(gram + alpha * identity, rhs)
        prediction = np.maximum(intercept + standardized[validation] @ coef, WIDTH_FLOOR)
        mse = np.mean((prediction - width[validation]) ** 2)
        candidates.append((mse, alpha, coef))
    _, alpha, coef = min(candidates, key=lambda candidate: candidate[0])
    return alpha, np.maximum(intercept + standardized[evaluation] @ coef, WIDTH_FLOOR)


def metric_row(fold, model, actual, prediction, alpha=""):
    mae_pp = 100 * np.mean(np.abs(actual - prediction))
    corr = np.nan
    if np.ptp(actual) > 0 and np.ptp(prediction) > 0:
        corr = np.corrcoef(actual, prediction)[0, 1]
    return (fold, model, len(actual), alpha, mae_pp, corr)


def reproduce(directory):
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    with np.load(directory / "data.npz", allow_pickle=False) as data:
        ranges = data["x"][:, 5, :]
        bounds = data["y"]
    if ranges.shape[1] != 20 or bounds.shape != (len(ranges), 2):
        raise ValueError("Expected 20 daily ranges and two next-day return bounds per row.")
    if not np.isfinite(ranges).all() or not np.isfinite(bounds).all() or (bounds[:, 1] < bounds[:, 0]).any():
        raise ValueError("Inputs must be finite and lower return bounds must precede upper bounds.")

    # The training experiment used float32 labels and baseline ranges. The
    # benchmark scored the return bounds after converting them to float64.
    training_width = (bounds[:, 1] - bounds[:, 0]) / 2
    actual = (bounds[:, 1].astype(np.float64) - bounds[:, 0]) / 2
    rolling = ranges.mean(axis=1) / 2
    ranges = ranges.astype(np.float64)
    observations, mean_predictions, ridge_predictions = [], [], []
    last_stop = 0
    for fold in protocol["folds"]:
        train, validation, evaluation = (slice(*fold["indices"][stage]) for stage in ("T", "V", "E"))
        if not (0 <= train.start < train.stop < validation.start < validation.stop < evaluation.start
                < evaluation.stop <= len(ranges)) or evaluation.start < last_stop:
            raise ValueError(f"Invalid or overlapping time windows in fold {fold['fold']}.")
        last_stop = evaluation.stop
        alpha, ridge = fit_ridge(ranges, training_width, train, validation, evaluation)
        observed = actual[evaluation]
        mean_prediction = rolling[evaluation]
        yield metric_row(fold["fold"], "rolling20", observed, mean_prediction)
        yield metric_row(fold["fold"], "Ridge_original_grid", observed, ridge, alpha)
        observations.append(observed)
        mean_predictions.append(mean_prediction)
        ridge_predictions.append(ridge)
    actual = np.concatenate(observations)
    yield metric_row("all", "rolling20", actual, np.concatenate(mean_predictions))
    yield metric_row("all", "Ridge_original_grid", actual, np.concatenate(ridge_predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT,
                        help="Directory containing data.npz and protocol.json from python -m forecasting.prepare")
    args = parser.parse_args()
    required = [args.input_dir / name for name in ("data.npz", "protocol.json")]
    for path in required:
        if not path.is_file():
            parser.error(f"Missing {path}. Run python -m forecasting.prepare first.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("fold", "model", "n_eval", "alpha", "mae_pp", "corr"))
    writer.writerows(reproduce(args.input_dir))


if __name__ == "__main__":
    main()
