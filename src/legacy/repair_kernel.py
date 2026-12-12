"""Estimator-aligned paired two-stage bootstrap kernel; no real-data loader.

This file never reads raw records, archived models, or predictions. A future
authorized runner must supply an audited fit/predict callback and local data.
Only synthetic tests are authorized/executed in the present repair stage.
"""
from __future__ import annotations
import numpy as np

METRICS = ('RMSE', 'MAE', 'R2', 'CITL', 'calibration_slope')


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.ndim != 1 or p.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid finite paired outcome/prediction arrays')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        residual = y - p
        yc, pc = y - y.mean(), p - p.mean()
        den, pden = np.dot(yc, yc), np.dot(pc, pc)
        if not np.isfinite([den,pden]).all() or den <= 1e-12 or pden <= 1e-12:
            raise ValueError('Non-estimable variance: stop, never silently drop a resample')
        result = np.array([np.sqrt(np.mean(residual**2)), np.mean(abs(residual)),
                           1 - np.dot(residual, residual) / den, residual.mean(),
                           np.dot(pc, yc) / pden])
    if not np.isfinite(result).all():
        raise ValueError('Non-finite metric; stop')
    return result


def take(x, idx):
    return x.iloc[idx].reset_index(drop=True) if hasattr(x, 'iloc') else x[idx]


def corrected_pair(x, y, fit_predict_pair, inner_b, seed):
    """Callback(train_x, train_y, eval_x) -> (M0_predictions, M1_predictions).

    Each callback must fit both layers and their preprocessing on train only.
    Evaluate the concatenated bootstrap training and parent sample in one call,
    so both performance values come from the exact same fitted states.
    """
    y = np.asarray(y, float)
    if len(x) != len(y) or len(y) < 3 or inner_b < 2:
        raise ValueError('Invalid sample or inner bootstrap count')
    if hasattr(x, 'iloc'):
        import pandas as pd
        concat = lambda a, b: pd.concat([a, b], ignore_index=True)
    else:
        concat = lambda a, b: np.concatenate([a, b], axis=0)
    apparent = np.stack([metrics(y, p) for p in fit_predict_pair(x, y, x)])
    if apparent.shape != (2, len(METRICS)):
        raise ValueError('Exactly two frozen model layers required')
    optimism = np.zeros_like(apparent)
    rng = np.random.default_rng(seed)
    for _ in range(inner_b):
        idx = rng.integers(0, len(y), size=len(y))
        xb, yb = take(x, idx), y[idx]
        predictions = fit_predict_pair(xb, yb, concat(xb, x))
        if len(predictions) != 2:
            raise ValueError('Exactly two layers required')
        for role, pred in enumerate(predictions):
            pred = np.asarray(pred, float)
            if pred.shape != (2 * len(y),):
                raise ValueError('Prediction length mismatch')
            with np.errstate(over='raise', invalid='raise'):
                optimism[role] += metrics(yb, pred[:len(y)]) - metrics(y, pred[len(y):])
    with np.errstate(over='raise', invalid='raise'):
        corrected = apparent - optimism / inner_b
        delta = corrected[1] - corrected[0]
    if not np.isfinite(corrected).all() or not np.isfinite(delta).all():
        raise ValueError('Non-finite corrected estimator; stop')
    return corrected, delta


def two_stage(x, y, fit_predict_pair, inner_b, outer_b,
              point_seed=20261010, outer_seed=2026101201):
    """Return aggregate performance replicates, never participant predictions.

    Every outer draw reruns the *entire same corrected estimator*, with the
    same inner B as the full-sample point. M0/M1 share all sampling indices.
    Exceptions propagate: failure is not a license to omit paired draws.
    """
    if outer_b < 2:
        raise ValueError('At least two outer replicates required')
    y = np.asarray(y, float)
    point, delta = corrected_pair(x, y, fit_predict_pair, inner_b, point_seed)
    seeds = np.random.SeedSequence(outer_seed).spawn(outer_b)
    values = np.empty((outer_b, 2, len(METRICS)))
    for i, seed in enumerate(seeds):
        sample_seed, validation_seed = seed.spawn(2)
        idx = np.random.default_rng(sample_seed).integers(0, len(y), len(y))
        values[i], _ = corrected_pair(take(x, idx), y[idx], fit_predict_pair,
                                      inner_b, validation_seed)
    with np.errstate(over='raise', invalid='raise'):
        deltas = values[:, 1] - values[:, 0]
        result = {'point': point, 'delta': delta,
                  'ci': np.quantile(values, [.025, .975], axis=0),
                  'delta_ci': np.quantile(deltas, [.025, .975], axis=0),
                  'outer_corrected_metrics': values, 'outer_corrected_deltas': deltas}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('Non-finite interval or replicate; stop')
    return result
