import json

import numpy as np
import pandas as pd

from trading import backtest as trading


def test_fold_selection_uses_prior_observations_and_preserves_tie_order():
    dates = pd.DataFrame({"fold": [1, 1, 2, 2], "stage": ["C", "E", "C", "E"],
                          "actual_half": [2., 99., 1., 99.], "CRM": [2., 3., 3., 4.],
                          "CNN": [2., 8., 1., 5.]})
    chosen, ranks = trading.select_widths(dates, ["CRM", "CNN"])
    assert chosen.tolist() == [2., 3., 1., 5.]
    assert ranks.loc[ranks["rank"].eq(1), "strategy"].tolist() == ["CRM", "CNN"]


def trading_panel():
    parts = []
    for fold in range(1, 7):
        dates = pd.bdate_range(f"{2000 + 2*fold}-01-01", periods=328)
        origins = np.r_[np.arange(126), np.arange(127, 327)]
        parts.append(pd.DataFrame(dict(fold=fold, stage=np.where(origins < 126, "Cval", "E"),
            date=dates[origins], target_date=dates[origins + 1], entry=100., exit=101.,
            point=np.where(origins < 63, .01, np.where(origins < 126, .02, .005)),
            center=0., pred_oc=np.where((origins < 63) | (origins == 127), 0., 1.),
            actual_half=.1, width=.1)))
    return trading.validate(pd.concat(parts, ignore_index=True), ["width"])


def test_zero_direction_preserves_gate_but_never_opens_position(monkeypatch):
    monkeypatch.setattr(trading, "BUDGETS", [50])
    ledger, cuts = trading.replay(trading_panel(), ["width"])
    width = cuts[cuts.strategy == "width"]
    # All 63 low-score calibration dates have a zero direction, but qualify for fitting the gate.
    np.testing.assert_allclose(width.cutoff, .1)
    assert width.calibration_trades.eq(0).all()
    zero = ledger[ledger.direction == 0]
    assert len(zero) == 12  # one evaluation day per fold for the baseline and the width strategy
    assert zero[["size", "gross", "fee", "net"]].eq(0).all().all()
    assert ledger.loc[ledger.direction != 0, "size"].eq(1).all()


def test_evaluation_data_never_recalibrate_thresholds(monkeypatch):
    monkeypatch.setattr(trading, "BUDGETS", [20, 25])
    panel = trading_panel()
    before, limits = trading.replay(panel, ["width"])
    evaluation = panel.stage.eq("E")
    changed = panel.copy()
    changed.loc[evaluation, ["exit", "actual_half"]] *= 1.5
    after, _ = trading.replay(changed, ["width"])
    pd.testing.assert_series_equal(before["size"], after["size"])
    changed.loc[evaluation, "width"] *= .001
    _, new_limits = trading.replay(changed, ["width"])
    pd.testing.assert_frame_equal(limits.drop(columns="evaluation_trades"),
                                  new_limits.drop(columns="evaluation_trades"))


def test_prepared_data_and_existing_panel_replay_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(trading, "BUDGETS", [20, 25])
    origins = pd.bdate_range("2015-01-01", periods=1370)
    prices = pd.bdate_range(end=origins[-1] + pd.offsets.BDay(1), periods=len(origins) + 21)
    rng = np.random.default_rng(42)
    entry = 100 * np.exp(rng.normal(0, .002, len(prices)).cumsum())
    close = entry * (1 + rng.uniform(-.01, .01, len(entry)))
    raw = pd.DataFrame(dict(date=prices, open=entry, close=close,
                            high=np.maximum(entry, close) * 1.001, low=np.minimum(entry, close) * .999))
    raw.to_csv(tmp_path / "raw_prefix.csv", index=False)
    bounds = raw[["low", "high"]].div(raw.close.shift(1), axis=0).iloc[21:].to_numpy() - 1
    x = rng.uniform(.001, .02, size=(len(origins), 10, 20)).astype("float32")
    np.savez(tmp_path / "data.npz", x=x, y=bounds.astype("float32"),
             dates=origins.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
             target_dates=prices[21:].strftime("%Y-%m-%d").to_numpy(dtype="U10"))
    folds = []
    for fold in range(6):
        start = 170 + fold * 200
        indices = dict(T=[0, start-145], V=[start-143, start-139],
                       Cfit=[start-137, start-133], Cval=[start-128, start-2], E=[start, start+200])
        folds.append(dict(fold=fold+1, indices=indices))
    (tmp_path / "protocol.json").write_text(json.dumps(dict(folds=folds)), encoding="utf-8")

    panel = trading.build_panel(tmp_path)
    forecast = panel[trading.KEYS].copy()
    forecast["predicted"] = panel.S1 * 1.1
    forecast.to_csv(tmp_path / "width.csv", index=False)
    panel.assign(external=forecast.predicted).to_csv(tmp_path / "panel.csv", index=False)
    trading.main(["--input-dir", str(tmp_path), "--width", "external=" + str(tmp_path / "width.csv"),
                  "--out", str(tmp_path / "from_cache")])
    trading.main(["--panel", str(tmp_path / "panel.csv"), "--widths", "S1", "S2", "external",
                  "--out", str(tmp_path / "from_panel")])
    def load_results(directory, file):
        return pd.read_csv(tmp_path / directory / file)

    accounts = load_results("from_cache", "accounts.csv")
    pd.testing.assert_frame_equal(accounts, load_results("from_panel", "accounts.csv"), atol=1e-8, rtol=1e-8)
    daily = load_results("from_cache", "daily_returns.csv.gz")
    np.testing.assert_allclose(daily.fee, daily["size"] * 0.0005)
    base = daily[(daily.strategy == "S0") & (daily.budget_pct == 20)]
    assert len(base) == 1200
    expected = 100 * (np.prod(1 + base.net) - 1)
    result = accounts[(accounts.strategy == "S0") & (accounts.budget_pct == 20) & (accounts.fold == 0)]
    np.testing.assert_allclose(result.cumulative_pct, expected)
