"""Prepare the historical interval benchmarks from a user-supplied daily OHLCV file."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copper_prediction.features import build_cnn_matrix_from_features, build_target, copper_cnn_features
from copper_prediction.model import CopperIntervalPredictorConfig
from copper_prediction.width_quantiles import make_folds


def prepare(csv_path):
    config_dir = ROOT / "configs"
    config = json.loads((config_dir / "width_quantile_20261018.json").read_text(encoding="utf-8"))
    benchmark = json.loads((config_dir / "interval_model_benchmark_20261028.json").read_text(encoding="utf-8"))
    output = ROOT / benchmark["source"]
    if output.exists():
        raise FileExistsError(f"Input cache already exists: {output}. Use the prepared cache or a fresh checkout.")

    columns = ["date", "open", "high", "low", "close", "volume"]
    dates = pd.to_datetime(pd.read_csv(csv_path, usecols=["date"])["date"], format="%Y-%m-%d")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be unique and in ascending order.")
    count = int((dates <= config["raw_cutoff"]).sum())
    raw = pd.read_csv(csv_path, nrows=count, usecols=columns, parse_dates=["date"]).set_index("date")
    prices = raw[["open", "high", "low", "close"]]
    if not np.isfinite(raw.to_numpy(dtype=float)).all() or (prices <= 0).any().any() or (raw.volume < 0).any():
        raise ValueError("Daily prices must be finite and positive, and volume finite and nonnegative.")
    if (raw.low > prices.min(axis=1)).any() or (raw.high < prices.max(axis=1)).any():
        raise ValueError("Daily high and low must enclose the open and close prices.")
    origins = raw.loc[config["origin_start"] : config["origin_end"]].index
    if len(origins) != config["expected_samples"]:
        raise ValueError(f"Expected {config['expected_samples']} origins; found {len(origins)}. Check the trading calendar.")
    ends = [date.strftime("%Y-%m-%d") for date in (origins[0], origins[-1], raw.index[-1])]
    if ends != [config["origin_start"], config["origin_end"], config["raw_cutoff"]]:
        raise ValueError("Input dates do not match the protocol's first origin, last origin, and final target.")
    if raw.index.get_loc(origins[0]) < 20:
        raise ValueError("Supply at least 20 trading days before the first origin for features and previous closes.")

    features = copper_cnn_features(raw, eoi_publication_lag=1, eoi_feature_enabled=False)
    x = np.stack([build_cnn_matrix_from_features(features, day) for day in origins])
    y = np.stack([build_target(raw, day) for day in origins])
    target_dates = raw.index[raw.index.get_indexer(origins) + 1]
    folds = make_folds(len(origins), config["fold_count"], config["evaluation_size"],
                       config["base_validation_size"], config["calibration_fit_size"],
                       config["calibration_validation_size"], config["boundary_gap"])
    fold_records = []
    for number, fold in enumerate(folds, 1):
        fold_dates = {}
        for stage, idx in fold.items():
            fold_dates[stage] = {
                "n": len(idx),
                "start": str(origins[idx[0]].date()),
                "end": str(origins[idx[-1]].date()),
                "target_end": str(target_dates[idx[-1]].date()),
            }
        fold_records.append({
            "fold": number,
            "indices": {stage: [int(idx[0]), int(idx[-1] + 1)] for stage, idx in fold.items()},
            "dates": fold_dates,
        })
    model = CopperIntervalPredictorConfig(
        model_variant="cnn_only", cnn_normalization="none", width_specialist=True, width_specialist_channels=(5,)
    )
    protocol = dict(config, folds=fold_records, model_config=asdict(model))

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "inputs"
        staging.mkdir()
        raw.to_csv(staging / "raw_prefix.csv")
        np.savez_compressed(staging / "data.npz", x=x, y=y,
                            dates=origins.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
                            target_dates=target_dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"))
        (staging / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        seal = {(output / p.name).relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(staging.iterdir())}
        (staging / "preflight_seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Prepared {len(origins)} origins and {len(folds)} folds in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Licensed daily OHLCV data, in ascending date order.")
    prepare(parser.parse_args().csv)
