"""Interval baselines for the same rolling LME samples as the four-branch CNN."""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import lsq_linear
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from ..cnn import calibrate_scale
from . import imlp


MODELS = ("CRM", "CCRM", "BLU", "IRF", "IMLP")


def auxiliary_intervals(prices):
    """Twenty local endpoint lags and their next-session targets in local units."""
    previous = prices.close.to_numpy()[:-1]
    low = prices.low.to_numpy()[1:] / previous - 1
    high = prices.high.to_numpy()[1:] / previous - 1
    half = (prices.high.to_numpy()[1:] - prices.low.to_numpy()[1:]) / (2 * previous)
    scale = np.median(half[19:-1])
    if scale <= 0:
        raise ValueError("The auxiliary training median half-range must be positive.")
    center = (low + high) / (2 * scale)
    half = half / scale
    values = {}
    for name, series in (("low", center - half), ("high", center + half), ("half", half)):
        values[name] = sliding_window_view(series, 20)[:-1], series[20:]
    return values


def forecast_equation(method, equation, train, target, weight, validation, validation_y, x, seed):
    if method == "CCRM" and equation == "half":
        # Keep the intercept and sector slopes free. Only historical half-range slopes are nonnegative.
        design = np.column_stack((np.ones(len(train)), train))
        lower = np.r_[-np.inf, np.zeros(20), np.full(train.shape[1] - 20, -np.inf)]
        root = np.sqrt(weight)
        fit = lsq_linear(design * root[:, None], target * root, bounds=(lower, np.inf),
                         method="bvls", tol=1e-12)
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x[0] + x @ fit.x[1:]
    if method == "IRF":
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                      max_features=math.ceil(train.shape[1] / 3),
                                      bootstrap=True, random_state=seed, n_jobs=8)
    elif method == "IMLP":
        params, _ = imlp.fit_endpoint(train, target, weight / weight.sum(), validation,
                                      validation_y, seed + (10000 if equation == "high" else 0))
        return imlp.predict(x, params)
    else:
        model = LinearRegression()
    return model.fit(train, target, sample_weight=weight).predict(x)


def fit_interval_fold(method, low, high, endpoints, half, truth, stages, slots, auxiliary, seeds):
    """Calibrate each seed on London training days and average forecasts for each origin."""
    train, val = stages["T"], stages["V"]
    unit = np.median(half[train, -1])
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("The LME training median half-range must be positive.")
    signals = np.empty((len(truth), 0))
    if slots is not None:
        window = slots[:, 0, :].astype(float)
        signals = np.column_stack((window[:, -1], window[:, -5:].mean(axis=1), window.mean(axis=1)))

    local = {"low": (low / unit, endpoints[:, 0] / unit),
             "high": (high / unit, endpoints[:, 1] / unit)}
    # CRM derives its half from interval endpoints. CCRM uses the observed range channel.
    if method == "CCRM":
        local["half"] = half / unit, truth / unit
    else:
        local["half"] = (local["high"][0] - local["low"][0]) / 2, truth / unit
    equations = ("half",) if method in ("CCRM", "CRM") else ("low", "high")
    predictions = []
    for seed in seeds if method in ("IRF", "IMLP") else (0,):
        estimates = []
        for eq in equations:
            x, y = local[eq]
            london = np.column_stack((x, signals))
            features, response, weight = [london[train]], [y[train]], [np.ones(len(train))]
            for market in auxiliary:
                other_x, other_y = market[eq]
                if eq == "half" and method == "CRM":
                    other_x = (market["high"][0] - market["low"][0]) / 2
                    other_y = (market["high"][1] - market["low"][1]) / 2
                features.append(np.pad(other_x, ((0, 0), (0, signals.shape[1]))))
                response.append(other_y)
                weight.append(np.full(len(other_y), 0.25 * len(train) / len(other_y)))
            with threadpool_limits(limits=1):
                estimates.append(forecast_equation(method, eq, np.vstack(features),
                    np.concatenate(response), np.concatenate(weight), london[val], y[val], london, seed))
        raw = (estimates[0] if len(estimates) == 1 else (estimates[1] - estimates[0]) / 2) * unit
        if not np.isfinite(raw).all():
            raise ValueError(f"{method} produced nonfinite predictions.")
        raw = np.maximum(raw, 0)
        positive = train[raw[train] > 0]
        if not len(positive):
            raise ValueError(f"{method} has no positive training half-range forecasts.")
        predictions.append(calibrate_scale(truth[positive], raw[positive]) * raw)
    return np.mean(predictions, axis=0)
