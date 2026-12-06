"""Backtest next-day copper half-range forecasts at 5% to 100% participation.

With prepared LME data, S0 trades the common open-to-close direction daily.
S1 filters by the 20-day mean half-range and S2 by a five-penalty Ridge.
Use --width NAME=CSV to add a model's Cval and E half-range predictions.
Each forecast row requires fold, stage, date, target_date and predicted.
Prices are in their original units, forecasts are fractional returns.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from forecasting.baselines.ridge import DEFAULT_INPUT, PENALTIES, fit_ridge


BUDGETS = range(5, 101, 5)
ROUND_TRIP_COST = 5 / 10_000
KEYS = ["fold", "stage", "date", "target_date"]
FIELDS = ["point", "center", "pred_oc", "entry", "exit", "actual_half"]


def fit_signal(features, target, train, validation, output):
    """Keep the model fitted on T whose signed return forecasts minimize V MSE."""
    models = [Ridge(alpha=alpha, solver="cholesky").fit(features[train], target[train])
              for alpha in PENALTIES]
    losses = [np.mean((model.predict(features[validation]) - target[validation])**2)
              for model in models]
    return models[int(np.argmin(losses))].predict(features[output])


def build_panel(directory):
    raw = pd.read_csv(directory / "raw_prefix.csv").set_index("date")
    folds = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))["folds"]
    with np.load(directory / "data.npz", allow_pickle=False) as data:
        features, bounds = data["x"], data["y"]
        origins, targets = data["dates"], data["target_dates"]
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("Raw trading dates must be unique and sorted.")
    positions = raw.index.get_indexer(origins)
    if (positions < 0).any() or (np.diff(positions) <= 0).any():
        raise ValueError("Forecast origins must be present in the raw series and ordered.")
    if not np.array_equal(raw.index.get_indexer(targets), positions + 1):
        raise ValueError("Targets must be the next observed LME session after their origins.")
    if features.shape != (len(origins), 10, 20) or bounds.shape != (len(origins), 2):
        raise ValueError("Expected the arrays produced by forecasting.prepare.")

    following = raw.loc[targets]
    close = raw.loc[origins, "close"].to_numpy()
    entry, exit_price = following.open.to_numpy(), following.close.to_numpy()
    high, low = following.high.to_numpy(), following.low.to_numpy()
    width = (high - low) / (2 * close)
    # The original five-penalty width fit used the cached float32 endpoint labels.
    training_width = (bounds[:, 1] - bounds[:, 0]) / 2
    np.testing.assert_allclose(training_width, width, rtol=1e-5, atol=1e-8)
    ranges = features[:, 5, :].astype(np.float64)
    model_inputs = features[:, [3, 5], :].astype(np.float64).reshape(len(origins), -1)
    mean20 = ((raw.high - raw.low) / (2 * raw.close.shift(1))).rolling(20).mean().loc[origins].to_numpy()
    signals = {"point": exit_price / close - 1, "center": (high + low) / (2 * close) - 1,
               "pred_oc": exit_price / entry - 1}
    parts = []
    for fold in folds:
        split = {}
        last_label = None
        for name in ("T", "V", "Cfit", "Cval", "E"):
            start, stop = fold["indices"][name]
            if not 0 <= start < stop <= len(origins) or (last_label is not None and last_label >= origins[start]):
                raise ValueError(f"Fold {fold['fold']}: invalid or overlapping dates for {name}.")
            split[name] = np.arange(start, stop)
            last_label = targets[stop - 1]
        train, validation = split["T"], split["V"]
        ix = np.concatenate([split["Cval"], split["E"]])
        stages = ["C"] * len(split["Cval"]) + ["E"] * len(split["E"])
        scaled = (model_inputs - model_inputs[train].mean(axis=0)) / np.maximum(model_inputs[train].std(axis=0), 1e-6)
        forecasts = {name: fit_signal(scaled, values, train, validation, ix) for name, values in signals.items()}
        _, ridge_width = fit_ridge(ranges, training_width, train, validation, ix)
        parts.append(pd.DataFrame(dict(fold=fold["fold"], stage=stages, index=ix, date=origins[ix],
            target_date=targets[ix], entry=entry[ix], exit=exit_price[ix], actual_half=width[ix],
            S1=mean20[ix], S2=ridge_width, **forecasts)))
    return pd.concat(parts, ignore_index=True)


def attach_width(panel, spec):
    name, separator, filename = spec.partition("=")
    if not separator or not name or not filename or name in panel.columns or name == "S0":
        raise ValueError(f"Expected an unused strategy name and CSV path, got {spec!r}.")
    forecast = pd.read_csv(filename)
    required = [*KEYS, "predicted"]
    if not set(required).issubset(forecast.columns):
        raise ValueError(f"{filename}: expected {required}.")
    forecast["stage"] = forecast.stage.replace({"Cval": "C"})
    forecast = forecast.loc[forecast.stage.isin(["C", "E"])].copy()
    forecast = forecast.set_index(KEYS).sort_index()
    indexed = panel.set_index(KEYS).sort_index()
    if not forecast.index.is_unique or not forecast.index.equals(indexed.index):
        raise ValueError(f"{filename}: expected one forecast for every panel calibration and evaluation key.")
    if "actual" in forecast:
        np.testing.assert_allclose(forecast.actual, indexed.actual_half, atol=1e-8, rtol=1e-5,
                                   err_msg=f"{filename}: observed half-range differs from the LME labels.")
    indexed[name] = forecast.predicted
    return indexed.reset_index()



def validate(panel, widths):
    if len(widths) != len(set(widths)) or set(widths) & {"S0", *FIELDS, *KEYS}:
        raise ValueError("Provide distinct forecast column names. S0 is the daily-trading baseline.")
    missing = set(KEYS + FIELDS + widths) - set(panel.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    panel = panel[KEYS + FIELDS + widths].copy()
    panel["stage"] = panel.stage.replace({"Cval": "C"})
    if set(panel.fold) != set(range(1, 7)) or set(panel.stage) != {"C", "E"}:
        raise ValueError("Expected six folds numbered 1 through 6 and stages C and E.")
    for column in ["date", "target_date"]:
        dates = pd.to_datetime(panel[column], format="%Y-%m-%d", errors="raise")
        if dates.isna().any():
            raise ValueError(f"Missing {column}")
        panel[column] = dates.dt.strftime("%Y-%m-%d")
    if (panel.date >= panel.target_date).any() or panel.duplicated(["fold", "date"]).any():
        raise ValueError("Each forecast origin must be unique within its fold and precede its target.")
    if panel.duplicated(["fold", "target_date"]).any():
        raise ValueError("Repeated target date in a fold.")
    numeric = FIELDS + widths
    panel[numeric] = panel[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(panel[numeric].to_numpy()).all():
        raise ValueError("Forecasts, realized half-ranges and execution prices must be finite.")
    if (panel[["entry", "exit"]] <= 0).any().any() or (panel[["actual_half", *widths]] < 0).any().any():
        raise ValueError("Execution prices must be positive and half-ranges nonnegative.")
    panel = panel.sort_values(["fold", "date"]).reset_index(drop=True)
    last_evaluation = ""
    for fold, sample in panel.groupby("fold"):
        cal, test = sample.loc[sample.stage.eq("C")], sample.loc[sample.stage.eq("E")]
        if (len(cal), len(test)) != (126, 200):
            raise ValueError(f"Fold {fold}: expected 126 calibration and 200 evaluation rows.")
        if cal.target_date.max() >= test.date.min() or test.target_date.min() <= last_evaluation:
            raise ValueError(f"Fold {fold}: calibration labels or evaluation periods overlap.")
        last_evaluation = test.target_date.max()
    return panel


def score_limit(calibration_scores, budget):
    if len(calibration_scores) == 0:
        raise ValueError("No eligible signals in the calibration period.")
    cutoff = np.quantile(calibration_scores, budget / 100, method="inverted_cdf")
    below = np.count_nonzero(calibration_scores < cutoff)
    tied = np.count_nonzero(calibration_scores == cutoff)
    fraction = np.clip((budget / 100 * len(calibration_scores) - below) / tied, 0, 1)
    return cutoff, fraction


def replay(panel, widths):
    """Apply the per-model calibration cutoff, trading the common open-to-close direction."""
    records, limits = [], []
    for fold, rows in panel.groupby("fold"):
        is_cal = rows.stage.eq("C").to_numpy()
        eligible = rows.point.ne(0).to_numpy()
        has_direction = rows.pred_oc.ne(0).to_numpy()
        gap = (rows.point - rows.center).abs().to_numpy()
        # Match the original protocol's deterministic lottery on equal cutoff scores.
        ties = np.array([int(hashlib.sha256(("tie" + day).encode()).hexdigest()[:13], 16)
                         / 16**13 for day in rows.date])
        evaluation = rows.loc[~is_cal, ["fold", "date", "target_date", "entry", "exit", "actual_half"]].copy()
        evaluation["direction"] = np.sign(rows.loc[~is_cal, "pred_oc"]).astype(int)
        signed_return = evaluation.direction * (evaluation.exit / evaluation.entry - 1)
        for name in ["S0", *widths]:
            is_baseline = name == "S0"
            if not is_baseline:
                score = gap / np.maximum(rows[name].to_numpy(), 1e-6)
                calibration_scores = score[is_cal & eligible]
            for budget in BUDGETS:
                if is_baseline:
                    take = np.ones(len(rows), dtype=bool)
                    cutoff = fraction = np.nan
                else:
                    cutoff, fraction = score_limit(calibration_scores, budget)
                    take = eligible & ((score < cutoff) | ((score == cutoff) & (ties < fraction)))
                take = take & has_direction
                trades = take[~is_cal].astype(int)
                gross = trades * signed_return
                fee = trades * ROUND_TRIP_COST
                limits.append(dict(fold=fold, strategy=name, budget_pct=budget, cutoff=cutoff,
                                   tie_fraction=fraction, calibration_trades=int(take[is_cal].sum()),
                                   evaluation_trades=int(trades.sum())))
                records.append(evaluation.assign(strategy=name, budget_pct=budget,
                    half_forecast=np.nan if is_baseline else rows.loc[~is_cal, name],
                    size=trades, gross=gross, fee=fee, net=gross-fee))
    return pd.concat(records, ignore_index=True), pd.DataFrame(limits)


def metrics(days):
    net = days.net.to_numpy()
    equity = np.r_[1.0, np.cumprod(1 + net)]
    daily_sd = np.std(net, ddof=1)
    width = days.half_forecast
    correlation = np.nan
    if width.nunique() > 1 and days.actual_half.nunique() > 1:
        correlation = width.corr(days.actual_half)
    return dict(n=len(days), trades=int(days["size"].sum()),
                half_mae_pp=100 * (width - days.actual_half).abs().mean(), pearson=correlation,
                cumulative_pct=100 * (equity[-1] - 1),
                max_drawdown_pct=100 * np.min(equity / np.maximum.accumulate(equity) - 1),
                annualized_volatility_pct=100 * np.sqrt(252) * daily_sd,
                annualized_downside_deviation_pct=100 * np.sqrt(252 * np.mean(np.minimum(net, 0) ** 2)),
                sharpe=np.sqrt(252) * net.mean() / daily_sd if daily_sd > 0 else np.nan)


def summarize(ledger):
    result = []
    for (name, budget), group in ledger.groupby(["strategy", "budget_pct"], sort=False):
        days = group.sort_values("target_date")
        for fold, sample in [(0, days), *days.groupby("fold")]:
            result.append(dict(strategy=name, budget_pct=budget, fold=fold, **metrics(sample)))
    return pd.DataFrame(result)


def random_entry(ledger):
    """Same-budget Bernoulli entry on the common tape, one path across all six folds."""
    days = ledger.loc[ledger.strategy.eq("S0") & ledger.budget_pct.eq(20)].sort_values("target_date")
    unit_net = days.net.to_numpy()
    if not days.target_date.is_unique or len(days) != 1200:
        raise ValueError("Random entry requires one daily benchmark return for each evaluation date.")
    results = []
    for budget in (20, 25):
        seed, paths = 20261108, 10000
        rng = np.random.default_rng(seed)
        blocks = [rng.random((paths, len(block))) < budget / 100 for _, block in days.groupby("fold")]
        selected = np.column_stack(blocks) & days.direction.ne(0).to_numpy()
        batches = []
        for mask in np.array_split(selected, 40):
            equity = np.ones((len(mask), len(days) + 1))
            np.cumprod(1 + mask * unit_net, axis=1, out=equity[:, 1:])
            drawdown = (equity / np.maximum.accumulate(equity, axis=1) - 1).min(axis=1)
            batches.append(pd.DataFrame(dict(trades=mask.sum(axis=1), cumulative_pct=100*(equity[:, -1]-1),
                                             max_drawdown_pct=100*drawdown)))
        quantiles = pd.concat(batches).quantile([.025, .5, .975]).rename_axis("quantile")
        results.append(quantiles.reset_index().assign(budget_pct=budget, paths=paths, seed=seed))
    return pd.concat(results, ignore_index=True)


def select_widths(panel, candidates):
    """Choose the lowest preceding 126-day MAE for each fold and apply that choice to both stages."""
    rankings = []
    for fold, sample in panel.loc[panel.stage.eq("C")].groupby("fold"):
        errors = sample[candidates].sub(sample.actual_half, axis=0).abs().mean() * 100
        ordered = errors.sort_values(kind="stable").rename("mae_pp").rename_axis("strategy").reset_index()
        rankings.append(ordered.assign(fold=fold, rank=np.arange(1, len(ordered) + 1)))
    scores = pd.concat(rankings, ignore_index=True)
    result = pd.Series(index=panel.index, dtype=float)
    for row in scores.loc[scores["rank"].eq(1)].itertuples():
        inside = panel.fold.eq(row.fold)
        result.loc[inside] = panel.loc[inside, row.strategy]
    return result, scores



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input-dir", type=Path, help="Cache generated by python -m forecasting.prepare")
    source.add_argument("--panel", type=Path, help="Read an existing common daily panel (CSV or CSV.GZ)")
    parser.add_argument("--width", metavar="NAME=CSV", action="append", default=[],
                        help="Join a frozen CNN forecast to the prepared data; repeat for multiple models")
    parser.add_argument("--widths", nargs="+", help="With --panel, replay these half-range columns")
    parser.add_argument("--select", nargs="+", metavar="STRATEGY",
                        help="Compare these widths within one sector and select by prior 126-day MAE. "
                             "Exact ties favor the first listed candidate.")
    parser.add_argument("--random-entry", action="store_true",
                        help="Also simulate 10,000 random-entry paths at 20%% and 25%% budgets.")
    parser.add_argument("--out", type=Path, default=Path("outputs/trading"),
                        help="Directory for accounts, thresholds and daily returns (default: outputs/trading)")
    args = parser.parse_args(argv)

    if args.panel is None:
        if args.widths:
            parser.error("--widths selects columns in an existing --panel; use --width NAME=CSV with the cache")
        panel = build_panel(args.input_dir or DEFAULT_INPUT)
        widths = ["S1", "S2"]
        for spec in args.width:
            panel = attach_width(panel, spec)
            widths.append(spec.partition("=")[0])
    else:
        if args.width or not args.widths:
            parser.error("--panel requires --widths with its existing forecast column names")
        panel = pd.read_csv(args.panel)
        widths = args.widths

    panel = validate(panel, widths)
    if args.select:
        if ("validation_selected" in widths or len(set(args.select)) != len(args.select)
                or not set(args.select).issubset(widths)):
            parser.error("--select requires distinct supplied widths; validation_selected is reserved.")
        panel["validation_selected"], scores = select_widths(panel, args.select)
        widths = [*widths, "validation_selected"]
    ledger, limits = replay(panel, widths)
    accounts = summarize(ledger)
    args.out.mkdir(parents=True, exist_ok=True)
    accounts.to_csv(args.out / "accounts.csv", index=False)
    limits.to_csv(args.out / "thresholds.csv", index=False)
    ledger.to_csv(args.out / "daily_returns.csv.gz", index=False)
    if args.select:
        scores.to_csv(args.out / "validation_ranks.csv", index=False)
    if args.random_entry:
        random_entry(ledger).to_csv(args.out / "random_entry.csv", index=False)


if __name__ == "__main__":
    main()
