"""Multi-scale forecasts of the next session's relative half-range."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pool(series):
    """Daily, five-session and twenty-session amplitude at the forecast origin."""
    return torch.cat((series[:, :, -1:], F.avg_pool1d(series[:, :, -5:], 5),
                      F.avg_pool1d(series, 20)), dim=1)


class GroupedLags(nn.Module):
    """Three older weeks and five recent days, with unit-norm basis vectors."""

    def __init__(self):
        super().__init__()
        basis = torch.zeros(8, 20)
        for week in range(3):
            basis[week, 5 * week:5 * (week + 1)] = 1 / math.sqrt(5)
        basis[3:, 15:] = torch.eye(5)
        self.register_buffer("basis", basis)
        self.coefficients = nn.Parameter(torch.zeros(8))

    @property
    def weight(self):
        return (self.coefficients @ self.basis).reshape(1, 1, 20)

    def forward(self, copper):
        return F.conv1d(copper, self.weight)


class MultiscaleWidthCNN(nn.Module):
    """Base network or eight-lag/short-filter version, with two external slots."""

    def __init__(self, grouped_short=True, external=False, calendar=False):
        super().__init__()
        self.grouped_short = grouped_short
        self.lags = nn.Conv1d(1, 1, 20, bias=False)
        self.smooth = nn.Conv1d(3, 1, 1)
        self.interaction = nn.Conv1d(6, 6, 1)
        self.out = nn.Conv1d(6, 1, 1, bias=False)
        with torch.no_grad():
            self.lags.weight.zero_()
            self.smooth.weight.copy_(torch.tensor([.2, .4, .4]).view(1, 3, 1))
            self.smooth.bias.fill_(1)
            self.out.weight.zero_()
        self.second_supply = (
            nn.Parameter(self.interaction.weight[:, 3:].detach().clone()) if external else None
        )
        if grouped_short:
            self.kernel3 = nn.Parameter(torch.tensor([-.5, -.5, 1.]))
            self.kernel5 = nn.Parameter(torch.tensor([-1/3, -1/3, -1/3, .5, .5]))
            self.short_readout = nn.Linear(4, 1, bias=False)
            nn.init.zeros_(self.short_readout.weight)
            self.lags = GroupedLags()
        self.nyse_weight = nn.Parameter(torch.zeros(())) if calendar else None

    def forward(self, copper, external=None, nyse_closed=None):
        local = pool(copper)
        first = second = torch.zeros_like(local)
        if external is not None:
            first, second = pool(external[:, :1]), pool(external[:, 1:2])
        hidden = self.interaction(torch.cat((local, first), dim=1))
        if self.second_supply is not None:
            hidden = hidden + F.conv1d(second, self.second_supply)
        raw = self.smooth(local) + self.lags(copper) + self.out(F.silu(hidden))
        if self.grouped_short:
            summaries = []
            for kernel in (self.kernel3, self.kernel5):
                response = F.relu(F.conv1d(copper, kernel.view(1, 1, -1)))[:, 0]
                summaries.extend([response[:, -5:].mean(1), response.mean(1)])
            raw = raw + self.short_readout(torch.stack(summaries, dim=1)).unsqueeze(-1)
        width = (F.softplus(raw, beta=4) + 1e-6).flatten()
        if self.nyse_weight is not None and nyse_closed is not None:
            width = width * torch.exp(nyse_closed * self.nyse_weight)
        return width


def calibrate_scale(actual, predicted):
    """Minimize training MAE via a prediction-weighted median of actual/predicted."""
    if (predicted <= 0).any() or not np.isfinite(predicted).all():
        raise ValueError("Calibration requires finite positive forecasts.")
    ratios = actual / predicted
    order = np.argsort(ratios)
    cumulative = predicted[order].cumsum()
    return float(ratios[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def fit_fold(half_windows, truth, stages, slots, nyse_closed, auxiliary, *, seeds, epochs,
             grouped_short=True):
    """Train on T, select the earliest minimum V MSE, calibrate on T, and ensemble.

    Inputs use fractional returns. Each auxiliary (windows, targets) pair is
    already date-limited and expressed in that exchange's own training scale.
    """
    train, val = stages["T"], stages["V"]
    unit = np.median(half_windows[train, -1])
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("The median training half-range must be positive.")
    x = torch.as_tensor(half_windows[:, None, :] / unit - 1, dtype=torch.float32)
    y = torch.as_tensor(truth / unit, dtype=torch.float32)
    sector = torch.as_tensor(slots, dtype=torch.float32) if slots is not None else None
    events = torch.as_tensor(nyse_closed, dtype=torch.float32) if nyse_closed is not None else None
    forecasts = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = MultiscaleWidthCNN(grouped_short, sector is not None, events is not None)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
        batches = np.random.default_rng(seed)
        aux_batches = np.random.default_rng(seed + 9900)
        best_score = np.inf
        best_weights = None
        def predict(indices):
            return net(x[indices], None if sector is None else sector[indices],
                       None if events is None else events[indices])
        for _ in range(epochs):
            for batch in np.array_split(batches.permutation(train), math.ceil(len(train)/256)):
                loss = F.mse_loss(predict(batch), y[batch]) + .02 * net.lags.weight.square().sum()
                if auxiliary:
                    selections = [aux_batches.integers(len(target), size=len(batch))
                                  for _, target in auxiliary]
                    aux_x = torch.cat([series[idx] for (series, _), idx in zip(auxiliary, selections)])
                    aux_pred = net(aux_x).split(len(batch))
                    loss = loss + .25 * sum(
                        F.mse_loss(p, targets[idx]) for p, (_, targets), idx
                        in zip(aux_pred, auxiliary, selections)
                    )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                score = F.mse_loss(predict(val), y[val]).item()
            if score < best_score:
                best_score = score
                best_weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if best_weights is None:
            raise ValueError("Training produced no finite validation checkpoint.")
        net.load_state_dict(best_weights)
        with torch.inference_mode():
            raw = predict(slice(None)).double().numpy() * unit
        forecasts.append(calibrate_scale(truth[train], raw[train]) * raw)
    return np.mean(forecasts, axis=0)
