import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from forecasting.baselines.interval_cnn import IntervalCNN
from forecasting.data import make_folds, seed_all


def test_time_boundaries_and_disjoint_evaluations():
    folds = make_folds(2749)
    assert len(folds) == 6
    evaluated = []
    for fold in folds:
        stages = list(fold.values())
        for earlier, later in zip(stages, stages[1:]):
            assert earlier[-1] + 1 < later[0]
        assert len(fold["V"]) == len(fold["Cval"]) == 126
        assert len(fold["Cfit"]) == 252 and len(fold["E"]) == 200
        evaluated.extend(fold["E"])
    assert evaluated == list(range(1549, 2749))


def test_width_specialist_receives_half_range_gradient():
    seed_all(5)
    model = IntervalCNN()
    _, outputs = model(torch.randn(8, 10, 20), return_aux=True)
    loss = ((outputs["global_half_range"] - 0.03) ** 2).mean()
    loss.backward()
    assert model.width_specialist.regressor[-1].weight.grad.abs().sum() > 0
    assert model.head[-1].weight.grad is None


def test_mean_absolute_endpoint_error_equals_larger_component_error():
    center_error = np.array([-2.0, -0.5, 1.0, 3.0])
    half_error = np.array([0.1, 3.0, -1.5, 0.5])
    endpoint_mae = (np.abs(center_error - half_error) + np.abs(center_error + half_error)) / 2
    np.testing.assert_allclose(endpoint_mae, np.maximum(abs(center_error), abs(half_error)))
