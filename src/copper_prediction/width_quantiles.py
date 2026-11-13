"""Frozen-protocol next-day width experiment: scale and ordered quantiles."""
from __future__ import annotations

import copy
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TAUS = np.array([.5, .8, .9], dtype=np.float64)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def pinball(y, q, taus=TAUS):
    error = np.asarray(y)[..., None] - np.asarray(q)
    return np.maximum(taus * error, (taus - 1) * error)


def pinball_tensor(y, q):
    taus = q.new_tensor(TAUS)
    error = y[:, None] - q
    return torch.maximum(taus * error, (taus - 1) * error).mean()


def weighted_quantiles(values, weights, taus=TAUS):
    values, weights = np.asarray(values), np.asarray(weights)
    if len(values) == 0 or np.any(weights <= 0):
        raise ValueError('Nonempty observations and strictly positive weights required')
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    positions = np.searchsorted(cumulative, taus * cumulative[-1], side='left')
    return values[order[np.minimum(positions, len(order)-1)]]


def constant_multipliers(y, scale):
    # Original-unit pinball(r, s*k) equals s*pinball(r/s, k).
    return weighted_quantiles(np.asarray(y) / scale, scale)


def make_folds(n, count=6, evaluation=200, validation=126,
               calibration_fit=252, calibration_validation=126, gap=1):
    folds = []
    for f in range(count):
        e0 = n - count * evaluation + f * evaluation
        cv1 = e0 - gap
        cv0 = cv1 - calibration_validation
        cf1 = cv0 - gap
        cf0 = cf1 - calibration_fit
        v1 = cf0 - gap
        v0 = v1 - validation
        t1 = v0 - gap
        if t1 < 800:
            raise ValueError('Insufficient expanding training history')
        folds.append(dict(T=np.arange(t1), V=np.arange(v0, v1),
                          Cfit=np.arange(cf0, cf1), Cval=np.arange(cv0, cv1),
                          E=np.arange(e0, e0+evaluation)))
    return folds


class OrderedQuantiles(nn.Module):
    """Identical trainable capacity for direct and multiplicative prediction."""
    def __init__(self, inputs=21, hidden=16, initial=None):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, 3))
        initial = np.asarray(initial if initial is not None else [.7, 1.1, 1.5])
        increments = np.maximum(np.diff(np.r_[0., initial]), 1e-4)
        nn.init.zeros_(self.layers[-1].weight)
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor(np.log(np.expm1(increments)), dtype=torch.float32))

    def forward(self, x, scale=None):
        q = F.softplus(self.layers(x)).cumsum(dim=-1)
        return q if scale is None else q * scale[:, None]


def fit_quantiles(x, y, s, train_idx, val_idx, seed, conditional,
                  device, epochs=80, batch_size=32, lr=.001, weight_decay=1e-5):
    """Fit only Cfit; choose epoch on Cval; arrays y/s in percentage points."""
    seed_all(seed)
    mu, sd = x[train_idx].mean(0), np.maximum(x[train_idx].std(0), 1e-6)
    xt = torch.tensor((x-mu)/sd, dtype=torch.float32, device=device)
    yt = torch.tensor(y[train_idx], dtype=torch.float32, device=device)
    st = torch.tensor(s, dtype=torch.float32, device=device)
    initial = constant_multipliers(y[train_idx], s[train_idx]) if conditional else np.quantile(y[train_idx], TAUS)
    net = OrderedQuantiles(x.shape[1], initial=initial).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    best = float('inf')
    history, selected = [], None
    train_tensor = torch.as_tensor(train_idx, device=device)
    val_tensor = torch.as_tensor(val_idx, device=device)
    yv = torch.tensor(y[val_idx], dtype=torch.float32, device=device)
    for epoch in range(1, epochs+1):
        net.train()
        for positions in np.array_split(rng.permutation(len(train_idx)), int(np.ceil(len(train_idx)/batch_size))):
            pos = torch.as_tensor(positions, device=device)
            idx = train_tensor[pos]
            q = net(xt[idx], st[idx] if conditional else None)
            loss = pinball_tensor(yt[pos], q)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            score = float(pinball_tensor(yv, net(xt[val_tensor], st[val_tensor] if conditional else None)))
        history.append(dict(epoch=epoch, val_pinball_pct=score))
        if score < best:
            best = score
            selected = dict(epoch=epoch, model=copy.deepcopy(net.state_dict()),
                            optimizer=copy.deepcopy(optimizer.state_dict()),
                            rng_numpy=copy.deepcopy(rng.bit_generator.state),
                            rng_torch=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    assert selected is not None
    net.load_state_dict(selected['model'])
    net.eval()
    with torch.no_grad():
        predictions = net(xt, st if conditional else None).cpu().numpy()
    checkpoint = dict(**selected, scaler_mean=mu, scaler_std=sd, conditional=conditional,
                      initial=initial, parameters=sum(p.numel() for p in net.parameters()))
    return predictions, checkpoint, history
