"""Validation-selected endpoint MLP with paired initialization across sector inputs."""

import numpy as np
from scipy.optimize import minimize


HIDDEN = 10
MAX_STEPS = 1000
ERROR_GOAL = 1e-5
MIN_GRADIENT = 1e-6
PATIENCE = 25


def unpack(params, dimensions):
    end = dimensions * HIDDEN
    return (params[:end].reshape(dimensions, HIDDEN), params[end:end + HIDDEN],
            params[end + HIDDEN:-1], params[-1])


def predict(x, params):
    weights, bias, output, constant = unpack(params, x.shape[1])
    return np.tanh(x @ weights + bias) @ output + constant


def loss_gradient(params, x, target, weight):
    weights, bias, output, constant = unpack(params, x.shape[1])
    hidden = np.tanh(x @ weights + bias)
    residual = hidden @ output + constant - target
    loss = np.dot(weight, residual ** 2)
    delta = 2 * weight * residual
    backward = delta[:, None] * output * (1 - hidden ** 2)
    gradient = np.concatenate(((x.T @ backward).ravel(), backward.sum(axis=0),
                               hidden.T @ delta, [delta.sum()]))
    return loss, gradient


def fit_endpoint(x, target, weight, xv, yv, seed):
    # Paired initialization: the copper-only function starts identically in every input arm.
    rng = np.random.default_rng(seed)
    limit = np.sqrt(6 / (20 + HIDDEN))
    weights = np.zeros((x.shape[1], HIDDEN))
    weights[:20] = rng.uniform(-limit, limit, size=(20, HIDDEN))
    output = rng.uniform(-np.sqrt(6 / (HIDDEN + 1)), np.sqrt(6 / (HIDDEN + 1)), HIDDEN)
    initial = np.r_[weights.ravel(), np.zeros(HIDDEN), output, np.dot(weight, target)]
    best = None
    best_score = np.inf
    best_step = step = 0
    reason = ""

    def select(params):
        nonlocal best, best_score, best_step, step, reason
        step += 1
        score = np.mean((predict(xv, params) - yv) ** 2)
        if score < best_score:
            best_score, best_step, best = score, step, params.copy()
        elif step - best_step >= PATIENCE:
            reason = "validation_patience"
            raise StopIteration
        if np.dot(weight, (predict(x, params) - target) ** 2) <= ERROR_GOAL:
            reason = "training_error_goal"
            raise StopIteration

    result = minimize(loss_gradient, initial, args=(x, target, weight), method="L-BFGS-B", jac=True,
                      callback=select, options=dict(maxiter=MAX_STEPS, gtol=MIN_GRADIENT,
                                                    ftol=1e-12, maxls=40))
    if best is None or not np.isfinite(best_score):
        raise RuntimeError(f"Failed to fit IMLP: {result.message}")
    if result.status not in (0, 1, 99):
        raise RuntimeError(f"IMLP optimization failed: {result.message}")
    return best, dict(steps=step, best_step=best_step, validation_mse=best_score,
                      training_mse=np.dot(weight, (predict(x, best) - target) ** 2),
                      stop=reason or result.message)
