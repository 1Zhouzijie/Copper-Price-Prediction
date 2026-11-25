"""Construct two fold-specific, as-of external inputs for the half-range CNN."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata


def normalized_windows(daily, fitting_days):
    level = np.nanmedian(daily[fitting_days])
    if not np.isfinite(level) or level <= 0:
        raise ValueError("The external signal needs a positive training median.")
    values = np.nan_to_num(daily / level - 1, nan=0).clip(-1, 10)
    return sliding_window_view(values.astype(np.float32), 20)


def projection(signed, train, relative_width):
    """Rank-weighted whitened scatter, fitted only to completed training labels."""
    complete = train[np.isfinite(signed[train + 19]).all(axis=1)]
    rows = signed[complete + 19]
    if len(rows) < 100 or len(rows) <= 8 * rows.shape[1]:
        raise ValueError("The supervised sector projection has too few complete training rows.")
    center, spread = rows.mean(0), rows.std(0)
    if np.any(spread <= 0):
        raise ValueError("Constant training columns in the supervised projection.")
    z = ((rows - center) / spread).clip(-4, 4)
    offset = z.mean(0)
    z -= offset
    eigen, vectors = np.linalg.eigh(z.T @ z / len(z) + .1 * np.eye(z.shape[1]))
    whitening = (vectors / np.sqrt(eigen)) @ vectors.T
    white = z @ whitening
    ranks = 2 * rankdata(relative_width[complete]) / (len(rows) + 1) - 1
    values, directions = np.linalg.eigh(white.T @ (white * ranks[:, None]) / len(rows))
    loading = whitening @ directions[:, np.argmax(np.abs(values))]
    loading /= np.linalg.norm(loading)
    features = ((signed - center) / spread).clip(-4, 4) - offset
    available = np.isfinite(features)
    norm = np.sqrt(available @ np.square(loading))
    score = np.divide(np.abs(np.nan_to_num(features) @ loading), norm,
                      out=np.zeros(len(signed)), where=norm > 1e-12)
    score[available.sum(1) < 2] = np.nan
    return normalized_windows(score, complete + 19)


def sector_slots(signed, train, half_windows, truth, method):
    """signed contains 19 warmup sessions followed by one row per LME origin.

    Only information released by the corresponding LME close may enter a row.
    Each sector column is one node; missing observations may be NaN.
    """
    days = train + 19
    if method.startswith("median"):
        magnitudes = np.abs(signed)
        scales = np.nanmean(magnitudes[days], axis=0)
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("Every sector node needs positive mean training magnitude.")
        daily = np.ma.median(np.ma.masked_invalid(magnitudes / scales), axis=1).filled(np.nan)
    else:
        complete = signed[days]
        complete = complete[np.isfinite(complete).all(axis=1)]
        if len(complete) <= signed.shape[1] or np.any(complete.std(0) <= 0):
            raise ValueError("RMS needs complete training observations and varying nodes.")
        standardized = (signed - complete.mean(0)) / complete.std(0)
        count = np.isfinite(standardized).sum(axis=1)
        daily = np.sqrt(np.divide(np.nansum(standardized ** 2, axis=1), count,
                                  out=np.full(len(signed), np.nan), where=count >= 2))
    first = normalized_windows(daily, days)
    second = first
    if method.endswith("-supervised"):
        trailing_width = half_windows.mean(axis=1)
        if np.any(trailing_width[train] <= 0):
            raise ValueError("Supervision needs positive trailing training widths.")
        response = np.zeros(len(truth))
        response[train] = truth[train] / trailing_width[train]
        second = projection(signed, train, response).copy()
        # Fit four separate projections for the training rows. Purge 20 origins
        # on both sides so the held-out block never supplies its own labels.
        for held_out in np.array_split(train, 4):
            other = train[(train < held_out[0] - 20) | (train > held_out[-1] + 20)]
            second[held_out] = projection(signed, other, response)[held_out]
    return np.stack((first, second), axis=1)
