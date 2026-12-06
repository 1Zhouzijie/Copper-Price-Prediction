"""Train a half-range CNN or interval baseline on the same six LME rolling folds."""

import argparse
import json
import os
from pathlib import Path
import tempfile

# The archived CPU runs used sequential MKL alongside PyTorch's OpenMP runtime.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import torch

ROOT = Path(__file__).resolve().parents[1]
from .cnn import fit_fold
from .baselines.interval import MODELS, auxiliary_intervals, fit_interval_fold
from .signals import sector_slots


def indexed_csv(path):
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans or not (
        frame.index.is_unique and frame.index.is_monotonic_increasing
    ):
        raise ValueError(f"{path} needs unique, increasing session dates.")
    return frame


def auxiliary_prices(prices, start, end, exchange):
    # The final COMEX close on the LME cutoff date has not yet been observed.
    known = (prices.index < end) if exchange == "comex" else (prices.index <= end)
    sample = prices.loc[(prices.index >= start) & known, ["high", "low", "close"]]
    if len(sample) < 22 or not np.isfinite(sample.to_numpy()).all() or (sample <= 0).any().any():
        raise ValueError(f"Insufficient or invalid {exchange} OHLC observations.")
    if (sample.high < sample.close).any() or (sample.low > sample.close).any():
        raise ValueError(f"{exchange} high and low must enclose close.")
    return sample


def auxiliary_task(sample):
    daily = (sample.high - sample.low).to_numpy()[1:] / (2 * sample.close.to_numpy()[:-1])
    windows, targets = sliding_window_view(daily, 20)[:-1], daily[20:]
    unit = np.median(windows[:, -1])
    if unit <= 0:
        raise ValueError(f"{exchange} has zero median training amplitude.")
    return (torch.tensor(windows[:, None, :] / unit - 1, dtype=torch.float32),
            torch.tensor(targets / unit, dtype=torch.float32))


def load_stages(specification, origins, targets):
    stages = {}
    last_label = None
    for name in ("T", "V", "Cfit", "Cval", "E"):
        start, stop = specification["indices"][name]
        if not (0 <= start < stop <= len(origins)):
            raise ValueError(f"Invalid bounds for {name}.")
        if last_label is not None and last_label >= origins[start]:
            raise ValueError(f"Unmatured labels cross into {name}.")
        stages[name] = np.arange(start, stop)
        last_label = targets[stop - 1]
    return stages


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if (args.signals == "none") != (args.sector is None):
        raise ValueError("Supply --sector with one external --signals method.")
    if (args.shfe is None) != (args.comex is None):
        raise ValueError("Supply both --shfe and --comex for cross-exchange training.")
    if args.model != "CNN" and (args.calendar or args.signals not in ("none", "median")):
        raise ValueError("Interval baselines use either copper alone or a sector median without a calendar.")
    if args.epochs <= 0 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError("Use positive epochs and distinct nonnegative seeds.")
    torch.set_num_threads(1)
    with np.load(args.input_dir / "data.npz", allow_pickle=False) as data:
        origins = pd.DatetimeIndex(pd.to_datetime(data["dates"]))
        targets = pd.DatetimeIndex(pd.to_datetime(data["target_dates"]))
        features = data["x"]
        half = features[:, 5, :].astype(float) / 2
        low, high = features[:, 2, :].astype(float), features[:, 1, :].astype(float)
        endpoints = data["y"].astype(float)
        truth = np.diff(endpoints, axis=1).ravel() / 2
    dates_valid = all(d.is_monotonic_increasing and d.is_unique and not d.hasnans
                      for d in (origins, targets))
    if not dates_valid or not (origins < targets).all():
        raise ValueError("Dates must be increasing, with each origin before its target.")
    if (half.shape != (len(origins), 20) or truth.shape != (len(origins),)
            or not np.isfinite(half).all() or not np.isfinite(truth).all()
            or (half < 0).any() or (truth < 0).any()):
        raise ValueError("Expected finite nonnegative half-ranges and 20-session histories.")
    signed = None
    if args.sector:
        raw_dates = indexed_csv(args.input_dir / "raw_prefix.csv").index
        first = raw_dates.get_loc(origins[0])
        if first < 19:
            raise ValueError("The panel requires 19 warmup dates before the first origin.")
        required = raw_dates[first - 19:first].append(origins)
        sector = indexed_csv(args.sector)
        if not required.isin(sector.index).all() or sector.shape[1] < 2:
            raise ValueError("Provide a signed sector panel for every LME origin and its 19-day warmup.")
        signed = sector.loc[required].to_numpy(dtype=float)
        if np.isinf(signed).any():
            raise ValueError("Use empty cells for unavailable sector observations.")
    events = None
    if args.calendar:
        flags = indexed_csv(args.calendar).reindex(origins)["nyse_closed"]
        if not flags.isin([0, 1]).all():
            raise ValueError("Calendar must give 0 or 1 for every forecast origin.")
        events = flags.to_numpy(dtype=np.float32)
    exchanges = {name: indexed_csv(path) for name, path in
                 (("shfe", args.shfe), ("comex", args.comex)) if path is not None}
    protocol = json.loads((args.input_dir / "protocol.json").read_text(encoding="utf-8"))
    forecasts = []
    for fold in protocol["folds"]:
        stages = load_stages(fold, origins, targets)
        train = stages["T"]
        slots = sector_slots(signed, train, half, truth, args.signals) if signed is not None else None
        samples = [auxiliary_prices(prices, origins[train[0]], origins[train[-1]], key)
                   for key, prices in exchanges.items()]
        if args.model == "CNN":
            prediction = fit_fold(half, truth, stages, slots, events,
                                  [auxiliary_task(sample) for sample in samples],
                                  seeds=args.seeds, epochs=args.epochs,
                                  grouped_short=args.backbone == "grouped-short")
        else:
            prediction = fit_interval_fold(args.model, low, high, endpoints, half, truth, stages,
                                           slots, [auxiliary_intervals(s) for s in samples], args.seeds)
        for stage in ("Cval", "E"):
            ix = stages[stage]
            forecasts.append(pd.DataFrame(dict(fold=fold["fold"], stage=stage, date=origins[ix],
                                              target_date=targets[ix], actual=truth[ix],
                                              predicted=prediction[ix])))
    result = pd.concat(forecasts, ignore_index=True)
    evaluation = result.loc[result.stage == "E"]
    if evaluation.target_date.duplicated().any():
        raise ValueError("Evaluation folds must have non-overlapping dates.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        file = Path(temp) / args.output.name
        result.to_csv(file, index=False)
        os.replace(file, args.output)
    for name, rows in [*evaluation.groupby("fold"), ("all", evaluation)]:
        mae = 100 * (rows.predicted - rows.actual).abs().mean()
        print(f"{name}: n={len(rows)}, MAE (percentage points)={mae:.6f}, "
              f"Pearson={rows.predicted.corr(rows.actual):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("CNN", *MODELS), default="CNN",
                        help="Select one model; all write calibrated half-ranges for the same trading CLI.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "outputs/experiments/width_quantile_20261018",
                        help="Prepared data.npz, protocol.json and, for sector inputs, raw_prefix.csv.")
    parser.add_argument("--output", type=Path, required=True, help="New Cval/E daily prediction CSV.")
    parser.add_argument("--backbone", choices=["multiscale", "grouped-short"], default="grouped-short")
    parser.add_argument("--sector", type=Path, help="date + signed node changes aligned as of the LME close.")
    parser.add_argument("--signals", choices=["none", "median", "rms", "median-supervised", "rms-supervised"],
                        default="none")
    parser.add_argument("--calendar", type=Path,
                        help="CSV: origin date, nyse_closed (0/1 for the next scheduled LME session).")
    parser.add_argument("--shfe", type=Path, help="SHFE CSV: date,high,low,close (local trading dates).")
    parser.add_argument("--comex", type=Path, help="COMEX CSV: date,high,low,close (local trading dates).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 42, 71, 101])
    parser.add_argument("--epochs", type=int, default=90)
    run(parser.parse_args())
