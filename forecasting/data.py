"""Daily LME price features, next-session interval labels and rolling evaluation folds."""

import random

import numpy as np
import pandas as pd


def copper_cnn_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate ten price channels in the order used by the historical benchmarks."""
    frame = frame.sort_index()
    opening, high, low, closing = (frame[name] for name in ("open", "high", "low", "close"))
    prev_close = closing.shift(1)
    volume = frame["volume"].replace(0, np.nan)
    features = pd.DataFrame({
        "open_ret": (opening - prev_close) / prev_close,
        "high_ret": (high - prev_close) / prev_close,
        "low_ret": (low - prev_close) / prev_close,
        "close_ret": (closing - prev_close) / prev_close,
        "intraday_ret": (closing - opening) / opening,
        "range": (high - low) / prev_close,
        "upper_shadow": (high - np.maximum(opening, closing)) / prev_close,
        "lower_shadow": (np.minimum(opening, closing) - low) / prev_close,
        "volume_change": np.log(volume / volume.shift(1)),
        "oi_change": 0.0,  # Open interest was disabled in the published comparison.
    }, index=frame.index)
    return features.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_cnn_matrix_from_features(features: pd.DataFrame, end_date, window: int = 20) -> np.ndarray:
    """Return the trailing history including end_date in channels × sessions order."""
    stop = features.index.get_loc(end_date) + 1
    if stop < window or features.shape[1] != 10:
        raise ValueError("Each feature window requires ten channels and a full history.")
    return features.iloc[stop - window:stop].to_numpy(dtype=np.float32).T


def build_target(frame: pd.DataFrame, end_date) -> np.ndarray:
    """Return next-session low and high as fractional returns from the origin close."""
    position = frame.index.get_loc(end_date)
    if position + 1 >= len(frame):
        raise ValueError(f"No next session available after {end_date}.")
    base = float(frame.close.iloc[position])
    endpoints = frame.iloc[position + 1][["low", "high"]].to_numpy(dtype=np.float64)
    return ((endpoints - base) / base).astype(np.float32)


def seed_all(seed):
    """Fix the random streams and deterministic operations for the PyTorch baselines."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def make_folds(n, count=6, evaluation=200, validation=126,
               calibration_fit=252, calibration_validation=126, gap=1):
    """Build expanding training windows followed by V, Cfit, Cval, and E."""
    folds = []
    for fold in range(count):
        evaluation_start = n - (count - fold) * evaluation
        calibration_stop = evaluation_start - gap
        calibration_start = calibration_stop - calibration_validation
        fit_stop = calibration_start - gap
        fit_start = fit_stop - calibration_fit
        validation_stop = fit_start - gap
        validation_start = validation_stop - validation
        training_stop = validation_start - gap
        if training_stop < 800:
            raise ValueError("Insufficient expanding training history")
        folds.append({
            "T": np.arange(training_stop),
            "V": np.arange(validation_start, validation_stop),
            "Cfit": np.arange(fit_start, fit_stop),
            "Cval": np.arange(calibration_start, calibration_stop),
            "E": np.arange(evaluation_start, evaluation_start + evaluation),
        })
    return folds
