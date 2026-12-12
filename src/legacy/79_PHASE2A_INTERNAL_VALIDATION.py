#!/usr/bin/env python3
"""Phase 2A HRS-only nested internal validation.

This script reads only the HRS analytic source through file 78, keeps all
participant-level predictions in memory, and writes aggregate fold/summary
tables only. ELSA evaluation is fail-closed and binary/attrition analyses are
not implemented here by design.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


ALLOW_ELSA_EVALUATION = False
PHASE2A_CV_SEED = 20261012
PHASE2A_OOF_BOOTSTRAP_B = 1000
PHASE2A_OOF_BOOTSTRAP_SEED = 20261013
OLS_BOOTSTRAP_B = 1000
OLS_BOOTSTRAP_SEED = 20261010
OUTER_REPEATS = 3
OUTER_FOLDS = 5
INNER_FOLDS = 5
TIE_TOLERANCE = 1e-12
EARLY_STOPPING_ROUNDS = 30
EN_ALPHA_GRID = [0.0, 0.25, 0.50, 0.75, 1.0]
EN_LAMBDA_RATIOS = np.geomspace(1.0, 1e-4, 30).tolist()
XGB_GRID = [
    {
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "min_child_weight": min_child_weight,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "n_estimators": n_estimators,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    }
    for max_depth in [1, 2]
    for learning_rate in [0.03, 0.07]
    for min_child_weight in [1, 5]
    for subsample in [0.80, 1.00]
    for colsample_bytree in [0.80, 1.00]
    for n_estimators in [200, 400]
]
if len(XGB_GRID) != 64:
    raise RuntimeError("The frozen XGBoost grid is not 64 combinations.")

M0_P = [
    "age_at_L",
    "sex",
    "harmonized_education",
    "memory_at_L",
    "self_rated_health_fair_or_worse",
    "mobility_any_difficulty",
    "CESD",
    "multimorbidity_count",
]
M1_P = M0_P + ["nearest_pre_cancer_memory", "pre_cancer_memory_slope"]
CONTINUOUS_BY_LAYER = {
    "M0-P": ["age_at_L", "memory_at_L", "CESD", "multimorbidity_count"],
    "M1-P": ["age_at_L", "memory_at_L", "CESD", "multimorbidity_count", "nearest_pre_cancer_memory", "pre_cancer_memory_slope"],
}
BINARY = ["sex", "self_rated_health_fair_or_worse", "mobility_any_difficulty"]
EDUCATION = ["harmonized_education"]
FEATURES_BY_LAYER = {"M0-P": M0_P, "M1-P": M1_P}
METRICS = ["RMSE", "MAE", "R2", "CITL", "calibration_slope"]


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_module(name: str, path: Path):
    if not path.exists():
        fail(f"Required Phase 2A script is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        fail(f"Could not load Phase 2A script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DesignPreprocessor:
    """Manual fixed design transformer with training-subset-only parameters."""

    def __init__(self, layer: str):
        if layer not in FEATURES_BY_LAYER:
            fail(f"Unknown model layer: {layer}")
        self.layer = layer
        self.features = FEATURES_BY_LAYER[layer]
        self.continuous = CONTINUOUS_BY_LAYER[layer]
        self.binary = BINARY
        self.education = EDUCATION
        self.parameters: dict[str, float] = {}
        self.feature_names = self.continuous + self.binary + ["harmonized_education_2", "harmonized_education_3"]
        self.fitted = False

    @staticmethod
    def _numeric(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce")

    @staticmethod
    def _mode(series: pd.Series, allowed: list[float] | None = None) -> float:
        values = pd.to_numeric(series, errors="coerce")
        if allowed is not None:
            values = values.where(values.isin(allowed))
        values = values.dropna()
        if values.empty:
            raise ValueError("A training subset contains no valid values for an imputation parameter.")
        counts = values.value_counts()
        max_count = counts.max()
        return float(sorted(float(x) for x in counts[counts == max_count].index)[0])

    def fit(self, frame: pd.DataFrame):
        for name in self.continuous:
            values = self._numeric(frame[name]).replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                raise ValueError(f"No valid training values for continuous predictor {name}.")
            self.parameters[name] = float(values.median())
        for name in self.binary:
            self.parameters[name] = self._mode(frame[name], [0.0, 1.0])
        self.parameters["harmonized_education"] = self._mode(frame["harmonized_education"], [1.0, 2.0, 3.0])
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("DesignPreprocessor must be fitted on a training subset first.")
        columns = []
        for name in self.continuous:
            values = self._numeric(frame[name]).replace([np.inf, -np.inf], np.nan).fillna(self.parameters[name])
            columns.append(values.to_numpy(dtype=float))
        for name in self.binary:
            values = self._numeric(frame[name]).where(self._numeric(frame[name]).isin([0.0, 1.0]))
            values = values.fillna(self.parameters[name])
            columns.append(values.to_numpy(dtype=float))
        education = self._numeric(frame["harmonized_education"]).where(
            self._numeric(frame["harmonized_education"]).isin([1.0, 2.0, 3.0])
        )
        education = education.fillna(self.parameters["harmonized_education"]).to_numpy(dtype=float)
        columns.append((education == 2.0).astype(float))
        columns.append((education == 3.0).astype(float))
        return np.column_stack(columns)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)


class FrozenPreprocessor(BaseEstimator, TransformerMixin):
    """A fitted transformer adapter so inner Elastic Net fits remain Pipelines."""

    def __init__(self, fitted_preprocessor: ColumnTransformer):
        self.fitted_preprocessor = fitted_preprocessor

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.fitted_preprocessor.transform(X)


def make_en_preprocessor(layer: str) -> ColumnTransformer:
    continuous = CONTINUOUS_BY_LAYER[layer]
    continuous_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True))]
    )
    education_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            (
                "onehot",
                OneHotEncoder(
                    categories=[[1.0, 2.0, 3.0]],
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=float,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("continuous", continuous_pipe, continuous),
            ("binary", binary_pipe, BINARY),
            ("education", education_pipe, EDUCATION),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def make_en_pipeline(layer: str, alpha_mix: float, lambda_value: float, seed: int) -> Pipeline:
    model = ElasticNet(
        alpha=float(lambda_value),
        l1_ratio=float(alpha_mix),
        fit_intercept=True,
        max_iter=100000,
        tol=1e-6,
        random_state=seed,
        selection="cyclic",
    )
    return Pipeline([("preprocessor", make_en_preprocessor(layer)), ("model", model)])


def metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(y_true) != len(prediction) or not np.isfinite(y_true).all() or not np.isfinite(prediction).all():
        return {name: np.nan for name in METRICS}
    residual = y_true - prediction
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    pred_centered = prediction - np.mean(prediction)
    slope_denominator = float(np.sum(pred_centered**2))
    slope = float(np.sum(pred_centered * (y_true - np.mean(y_true))) / slope_denominator) if slope_denominator > 1e-12 else np.nan
    return {
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "MAE": float(np.mean(np.abs(residual))),
        "R2": float(1.0 - np.sum(residual**2) / denominator) if denominator > 1e-12 else np.nan,
        "CITL": float(np.mean(residual)),
        "calibration_slope": slope,
    }


def metric_ci(y: np.ndarray, prediction: np.ndarray, b: int, seed: int) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y)
    values = {name: [] for name in METRICS}
    for _ in range(b):
        idx = rng.integers(0, n, size=n)
        current = metrics(y[idx], prediction[idx])
        for name in METRICS:
            values[name].append(current[name])
    return {
        name: (
            float(np.nanpercentile(np.asarray(vals, dtype=float), 2.5)),
            float(np.nanpercentile(np.asarray(vals, dtype=float), 97.5)),
        )
        for name, vals in values.items()
    }


def paired_delta_ci(y: np.ndarray, p0: np.ndarray, p1: np.ndarray, b: int, seed: int) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y)
    values = {name: [] for name in METRICS}
    for _ in range(b):
        idx = rng.integers(0, n, size=n)
        m0 = metrics(y[idx], p0[idx])
        m1 = metrics(y[idx], p1[idx])
        for name in METRICS:
            values[name].append(m1[name] - m0[name])
    return {
        name: (
            float(np.nanpercentile(np.asarray(vals, dtype=float), 2.5)),
            float(np.nanpercentile(np.asarray(vals, dtype=float), 97.5)),
        )
        for name, vals in values.items()
    }


def outer_splits(n: int) -> list[dict]:
    splits = []
    for repeat in range(1, OUTER_REPEATS + 1):
        splitter = KFold(
            n_splits=OUTER_FOLDS,
            shuffle=True,
            random_state=PHASE2A_CV_SEED + repeat - 1,
        )
        for fold, (train, test) in enumerate(splitter.split(np.arange(n)), start=1):
            splits.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "outer_split_id": f"R{repeat}F{fold}",
                    "seed": PHASE2A_CV_SEED + repeat - 1,
                    "train": np.asarray(train, dtype=int),
                    "test": np.asarray(test, dtype=int),
                }
            )
    return splits


def inner_splits(outer_train: np.ndarray, repeat: int, fold: int) -> list[tuple[np.ndarray, np.ndarray]]:
    seed = PHASE2A_CV_SEED + 1000 * repeat + fold
    splitter = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    local = np.arange(len(outer_train))
    return [(outer_train[train], outer_train[test]) for train, test in splitter.split(local)]


def index_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def write_split_manifest(path: Path, splits: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Output exists; use --overwrite explicitly: {path}")
    rows = []
    for split in splits:
        rows.append(
            {
                "outer_split_id": split["outer_split_id"],
                "repeat": split["repeat"],
                "fold": split["fold"],
                "split_seed": split["seed"],
                "train_N": len(split["train"]),
                "test_N": len(split["test"]),
                "train_index_sha256": index_hash(split["train"]),
                "test_index_sha256": index_hash(split["test"]),
                "contains_participant_ids": False,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def add_record(rows: list[dict], **kwargs) -> None:
    rows.append(kwargs)


def fit_ols(layer: str, X_train: pd.DataFrame, y_train: np.ndarray):
    prep = DesignPreprocessor(layer)
    design = prep.fit_transform(X_train)
    model = sm.OLS(y_train, sm.add_constant(design, has_constant="add")).fit()
    return model, prep


def predict_ols(model, prep: DesignPreprocessor, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(sm.add_constant(prep.transform(X), has_constant="add")), dtype=float)


def run_ols(X: pd.DataFrame, y: np.ndarray) -> dict:
    n = len(y)
    rng = np.random.default_rng(OLS_BOOTSTRAP_SEED)
    apparent = {layer: {metric: [] for metric in METRICS} for layer in ["M0-P", "M1-P"]}
    test_values = {layer: {metric: [] for metric in METRICS} for layer in ["M0-P", "M1-P"]}
    optimism = {layer: {metric: [] for metric in METRICS} for layer in ["M0-P", "M1-P"]}
    test_predictions = {layer: [] for layer in ["M0-P", "M1-P"]}
    failures = {layer: 0 for layer in ["M0-P", "M1-P"]}
    warning_count = {layer: 0 for layer in ["M0-P", "M1-P"]}

    full_models = {}
    full_apparent = {}
    for layer in ["M0-P", "M1-P"]:
        try:
            full_model, full_prep = fit_ols(layer, X[M0_P if layer == "M0-P" else M1_P], y)
            full_prediction = predict_ols(full_model, full_prep, X[M0_P if layer == "M0-P" else M1_P])
            full_models[layer] = (full_model, full_prep)
            full_apparent[layer] = metrics(y, full_prediction)
        except Exception as exc:
            failures[layer] += 1
            full_apparent[layer] = {metric: np.nan for metric in METRICS}

    for _ in range(OLS_BOOTSTRAP_B):
        sample = rng.integers(0, n, size=n)
        for layer in ["M0-P", "M1-P"]:
            columns = M0_P if layer == "M0-P" else M1_P
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model, prep = fit_ols(layer, X[columns].iloc[sample], y[sample])
                warning_count[layer] += len(caught)
                pred_boot = predict_ols(model, prep, X[columns].iloc[sample])
                pred_test = predict_ols(model, prep, X[columns])
                app = metrics(y[sample], pred_boot)
                tst = metrics(y, pred_test)
                test_predictions[layer].append(pred_test)
                for metric in METRICS:
                    apparent[layer][metric].append(app[metric])
                    test_values[layer][metric].append(tst[metric])
                    optimism[layer][metric].append(app[metric] - tst[metric])
            except Exception:
                failures[layer] += 1
                test_predictions[layer].append(np.full(n, np.nan))
                for metric in METRICS:
                    apparent[layer][metric].append(np.nan)
                    test_values[layer][metric].append(np.nan)
                    optimism[layer][metric].append(np.nan)

    rows = []
    corrected = {}
    for layer in ["M0-P", "M1-P"]:
        corrected[layer] = {}
        for metric in METRICS:
            app_values = np.asarray(apparent[layer][metric], dtype=float)
            test_metric_values = np.asarray(test_values[layer][metric], dtype=float)
            opt_values = np.asarray(optimism[layer][metric], dtype=float)
            finite_app = app_values[np.isfinite(app_values)]
            finite_opt = opt_values[np.isfinite(opt_values)]
            if len(finite_opt) == 0 or not np.isfinite(full_apparent[layer][metric]):
                corrected_value = np.nan
                opt_point = np.nan
                opt_ci = (np.nan, np.nan)
                corrected_ci = (np.nan, np.nan)
            else:
                opt_point = float(np.mean(finite_opt))
                opt_ci = (float(np.percentile(finite_opt, 2.5)), float(np.percentile(finite_opt, 97.5)))
                corrected_value = float(full_apparent[layer][metric] - opt_point)
                corrected_ci = (float(full_apparent[layer][metric] - opt_ci[1]), float(full_apparent[layer][metric] - opt_ci[0]))
            corrected[layer][metric] = corrected_value
            app_ci = (float(np.percentile(finite_app, 2.5)), float(np.percentile(finite_app, 97.5))) if len(finite_app) else (np.nan, np.nan)
            rows.append(
                {
                    "record_type": "summary",
                    "model_role": "A0" if layer == "M0-P" else "A1",
                    "model_layer": layer,
                    "estimate_type": "apparent_full_sample",
                    "metric": metric,
                    "point_estimate": full_apparent[layer][metric],
                    "ci_lower": app_ci[0],
                    "ci_upper": app_ci[1],
                    "mean_optimism": opt_point,
                    "B": OLS_BOOTSTRAP_B,
                    "seed": OLS_BOOTSTRAP_SEED,
                    "fit_failures": failures[layer],
                    "warning_count": warning_count[layer],
                    "N": n,
                    "validation_engine": "participant_bootstrap_optimism_correction",
                    "notes": "Full-sample apparent estimate is not primary evidence.",
                }
            )
            rows.append(
                {
                    "record_type": "summary",
                    "model_role": "A0" if layer == "M0-P" else "A1",
                    "model_layer": layer,
                    "estimate_type": "optimism",
                    "metric": metric,
                    "point_estimate": opt_point,
                    "ci_lower": opt_ci[0],
                    "ci_upper": opt_ci[1],
                    "mean_optimism": opt_point,
                    "B": OLS_BOOTSTRAP_B,
                    "seed": OLS_BOOTSTRAP_SEED,
                    "fit_failures": failures[layer],
                    "warning_count": warning_count[layer],
                    "N": n,
                    "validation_engine": "participant_bootstrap_optimism_correction",
                    "notes": "Optimism is apparent minus original-sample test performance.",
                }
            )
            rows.append(
                {
                    "record_type": "summary",
                    "model_role": "A0" if layer == "M0-P" else "A1",
                    "model_layer": layer,
                    "estimate_type": "optimism_corrected",
                    "metric": metric,
                    "point_estimate": corrected_value,
                    "ci_lower": corrected_ci[0],
                    "ci_upper": corrected_ci[1],
                    "mean_optimism": opt_point,
                    "B": OLS_BOOTSTRAP_B,
                    "seed": OLS_BOOTSTRAP_SEED,
                    "fit_failures": failures[layer],
                    "warning_count": warning_count[layer],
                    "N": n,
                    "validation_engine": "participant_bootstrap_optimism_correction",
                    "notes": "Primary OLS internal-validation estimate.",
                }
            )

    stable = all(failures[layer] == 0 for layer in ["M0-P", "M1-P"])
    delta_bootstrap = {}
    for metric in METRICS:
        values = []
        for i in range(OLS_BOOTSTRAP_B):
            p0 = test_predictions["M0-P"][i]
            p1 = test_predictions["M1-P"][i]
            if np.isfinite(p0).all() and np.isfinite(p1).all():
                values.append(metrics(y, p1)[metric] - metrics(y, p0)[metric])
        delta_bootstrap[metric] = np.asarray(values, dtype=float)
    return {
        "rows": rows,
        "corrected": corrected,
        "delta_bootstrap": delta_bootstrap,
        "stable": stable,
        "full_models": full_models,
    }


def lambda_max_from_transformed(Xt: np.ndarray, y: np.ndarray) -> float:
    centered = np.asarray(y, dtype=float) - float(np.mean(y))
    value = float(np.max(np.abs(np.asarray(Xt, dtype=float).T @ centered)) / max(len(y), 1))
    return max(value, 1e-8)


def fit_en_candidate(layer: str, X_train: pd.DataFrame, y_train: np.ndarray, X_valid: pd.DataFrame, alpha_mix: float, lambda_value: float, seed: int, fitted_preprocessor: ColumnTransformer | None = None):
    if fitted_preprocessor is None:
        pipeline = make_en_pipeline(layer, alpha_mix, lambda_value, seed)
    else:
        pipeline = Pipeline(
            [
                ("preprocessor", FrozenPreprocessor(fitted_preprocessor)),
                (
                    "model",
                    ElasticNet(
                        alpha=float(lambda_value),
                        l1_ratio=float(alpha_mix),
                        fit_intercept=True,
                        max_iter=100000,
                        tol=1e-6,
                        random_state=seed,
                        selection="cyclic",
                    ),
                ),
            ]
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(X_train, y_train)
    prediction = np.asarray(pipeline.predict(X_valid), dtype=float)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Elastic Net generated non-finite predictions.")
    return pipeline, prediction, len(caught), [str(w.message) for w in caught]


def choose_en_candidate(scores: dict[tuple[float, float], list[float]]) -> tuple[float, float, float]:
    candidates = []
    for (alpha_mix, ratio), values in scores.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == INNER_FOLDS:
            candidates.append((float(np.mean(finite)), alpha_mix, ratio))
    if not candidates:
        fail("No Elastic Net inner candidate completed.")
    best_score = min(x[0] for x in candidates)
    tied = [x for x in candidates if x[0] <= best_score + TIE_TOLERANCE]
    tied.sort(key=lambda x: (EN_ALPHA_GRID.index(x[1]), -x[2]))
    score, alpha_mix, ratio = tied[0]
    return alpha_mix, ratio, score


def inner_select_en(layer: str, X: pd.DataFrame, y: np.ndarray, outer_train: np.ndarray, repeat: int, fold: int) -> dict:
    scores = {(alpha, ratio): [] for alpha in EN_ALPHA_GRID for ratio in EN_LAMBDA_RATIOS}
    warning_count = 0
    failures = []
    for inner_train, inner_valid in inner_splits(outer_train, repeat, fold):
        X_train = X.iloc[inner_train][FEATURES_BY_LAYER[layer]]
        X_valid = X.iloc[inner_valid][FEATURES_BY_LAYER[layer]]
        y_train = y[inner_train]
        y_valid = y[inner_valid]
        probe = make_en_preprocessor(layer)
        try:
            Xt = np.asarray(probe.fit_transform(X_train, y_train), dtype=float)
            lam_max = lambda_max_from_transformed(Xt, y_train)
        except Exception as exc:
            failures.append(f"preprocessor:{type(exc).__name__}:{exc}")
            continue
        for alpha_mix in EN_ALPHA_GRID:
            for ratio in EN_LAMBDA_RATIOS:
                lambda_value = lam_max * ratio
                try:
                    _, prediction, warning_n, _ = fit_en_candidate(
                        layer,
                        X_train,
                        y_train,
                        X_valid,
                        alpha_mix,
                        lambda_value,
                        PHASE2A_CV_SEED,
                        fitted_preprocessor=probe,
                    )
                    warning_count += warning_n
                    scores[(alpha_mix, ratio)].append(metrics(y_valid, prediction)["RMSE"])
                except Exception as exc:
                    scores[(alpha_mix, ratio)].append(np.nan)
                    failures.append(f"candidate:{type(exc).__name__}:{exc}")
    alpha_mix, ratio, score = choose_en_candidate(scores)
    return {
        "alpha_mix": alpha_mix,
        "lambda_ratio": ratio,
        "inner_mean_RMSE": score,
        "inner_failures": len(failures),
        "inner_warning_count": warning_count,
        "inner_failure_examples": failures[:3],
    }


def run_en(X: pd.DataFrame, y: np.ndarray, splits: list[dict]) -> dict:
    n = len(y)
    all_rows = []
    summary = {}
    oof = {layer: np.full((n, OUTER_REPEATS), np.nan) for layer in ["M0-P", "M1-P"]}
    chosen = {layer: [] for layer in ["M0-P", "M1-P"]}
    outer_failures = {layer: 0 for layer in ["M0-P", "M1-P"]}
    for layer in ["M0-P", "M1-P"]:
        for split in splits:
            selected = inner_select_en(layer, X, y, split["train"], split["repeat"], split["fold"])
            columns = FEATURES_BY_LAYER[layer]
            X_train = X.iloc[split["train"]][columns]
            X_test = X.iloc[split["test"]][columns]
            y_train = y[split["train"]]
            y_test = y[split["test"]]
            probe = make_en_preprocessor(layer)
            try:
                Xt = np.asarray(probe.fit_transform(X_train, y_train), dtype=float)
                lambda_max = lambda_max_from_transformed(Xt, y_train)
                lambda_value = lambda_max * selected["lambda_ratio"]
                pipeline, prediction, warning_n, warning_text = fit_en_candidate(
                    layer,
                    X_train,
                    y_train,
                    X_test,
                    selected["alpha_mix"],
                    lambda_value,
                    PHASE2A_CV_SEED,
                )
                status = "PASS"
                fold_metrics = metrics(y_test, prediction)
                oof["M0-P" if layer == "M0-P" else "M1-P"][split["test"], split["repeat"] - 1] = prediction
                warning_count = selected["inner_warning_count"] + warning_n
                chosen[layer].append({**selected, "lambda_max": lambda_max, "lambda_value": lambda_value})
            except Exception as exc:
                outer_failures[layer] += 1
                status = "FAIL"
                fold_metrics = {metric: np.nan for metric in METRICS}
                warning_count = selected.get("inner_warning_count", 0)
                warning_text = [f"outer:{type(exc).__name__}:{exc}"]
                chosen[layer].append({**selected, "lambda_max": np.nan, "lambda_value": np.nan})
            add_record(
                all_rows,
                record_type="outer_fold",
                model_role="B0" if layer == "M0-P" else "B1",
                model_layer=layer,
                repeat=split["repeat"],
                fold=split["fold"],
                outer_split_id=split["outer_split_id"],
                train_N=len(split["train"]),
                test_N=len(split["test"]),
                RMSE=fold_metrics["RMSE"],
                MAE=fold_metrics["MAE"],
                R2=fold_metrics["R2"],
                CITL=fold_metrics["CITL"],
                calibration_slope=fold_metrics["calibration_slope"],
                alpha_mix=selected["alpha_mix"],
                lambda_ratio=selected["lambda_ratio"],
                lambda_max=chosen[layer][-1]["lambda_max"],
                lambda_value=chosen[layer][-1]["lambda_value"],
                inner_mean_RMSE=selected["inner_mean_RMSE"],
                inner_failures=selected["inner_failures"],
                warning_count=warning_count,
                fit_status=status,
                failure_detail="; ".join(warning_text[:2]),
                validation_engine="nested_5x3_outer_5_inner",
                seed=PHASE2A_CV_SEED,
            )

        averaged = np.nanmean(oof[layer], axis=1)
        if not np.isfinite(averaged).all():
            stable = False
            summary[layer] = {metric: np.nan for metric in METRICS}
            ci = {metric: (np.nan, np.nan) for metric in METRICS}
        else:
            stable = outer_failures[layer] == 0
            summary[layer] = metrics(y, averaged)
            ci = metric_ci(y, averaged, PHASE2A_OOF_BOOTSTRAP_B, PHASE2A_OOF_BOOTSTRAP_SEED + (0 if layer == "M0-P" else 1))
        for metric in METRICS:
            fold_values = [row[metric] for row in all_rows if row.get("model_layer") == layer and row.get("record_type") == "outer_fold"]
            finite_fold = np.asarray(fold_values, dtype=float)
            finite_fold = finite_fold[np.isfinite(finite_fold)]
            add_record(
                all_rows,
                record_type="oof_summary",
                model_role="B0" if layer == "M0-P" else "B1",
                model_layer=layer,
                metric=metric,
                point_estimate=summary[layer][metric],
                ci_lower=ci[metric][0],
                ci_upper=ci[metric][1],
                mean_outer_fold=float(np.mean(finite_fold)) if len(finite_fold) else np.nan,
                sd_outer_fold=float(np.std(finite_fold, ddof=1)) if len(finite_fold) > 1 else np.nan,
                n_outer_folds=len(finite_fold),
                outer_failures=outer_failures[layer],
                N=n,
                validation_engine="pooled_averaged_OOF_nested_CV",
                resampling_B=PHASE2A_OOF_BOOTSTRAP_B,
                seed=PHASE2A_OOF_BOOTSTRAP_SEED,
                stable=stable,
                notes="OOF predictions are held in memory only; no participant-level prediction file is written.",
            )
    return {
        "rows": all_rows,
        "summary": summary,
        "oof": {layer: np.nanmean(oof[layer], axis=1) for layer in ["M0-P", "M1-P"]},
        "chosen": chosen,
        "outer_failures": outer_failures,
        "stable": {layer: outer_failures[layer] == 0 and np.isfinite(np.nanmean(oof[layer], axis=1)).all() for layer in ["M0-P", "M1-P"]},
    }


def xgb_candidate(params: dict, early_stopping: bool, seed: int) -> XGBRegressor:
    kwargs = {
        **params,
        "objective": "reg:squarederror",
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": 0,
        "eval_metric": "rmse",
    }
    if early_stopping:
        kwargs["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
    return XGBRegressor(**kwargs)


def xgb_tie_key(params: dict) -> tuple:
    return (
        int(params["max_depth"]),
        int(params["n_estimators"]),
        int(params["min_child_weight"] * -1),
        float(params["learning_rate"]),
        float(params["subsample"]),
        float(params["colsample_bytree"]),
    )


def choose_xgb_candidate(scores: dict[tuple, list[float]], params_by_key: dict[tuple, dict]) -> tuple[dict, float]:
    candidates = []
    for key, values in scores.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == INNER_FOLDS:
            candidates.append((float(np.mean(finite)), params_by_key[key]))
    if not candidates:
        fail("No XGBoost inner candidate completed.")
    best_score = min(x[0] for x in candidates)
    tied = [x for x in candidates if x[0] <= best_score + TIE_TOLERANCE]
    tied.sort(key=lambda x: xgb_tie_key(x[1]))
    return tied[0][1], tied[0][0]


def inner_select_xgb(layer: str, X: pd.DataFrame, y: np.ndarray, outer_train: np.ndarray, repeat: int, fold: int) -> dict:
    scores = {tuple(sorted(params.items())): [] for params in XGB_GRID}
    params_by_key = {tuple(sorted(params.items())): params for params in XGB_GRID}
    failures = []
    best_iterations = []
    for inner_no, (inner_train, inner_valid) in enumerate(inner_splits(outer_train, repeat, fold), start=1):
        stop_train, stop_eval = train_test_split(
            inner_train,
            test_size=0.20,
            random_state=PHASE2A_CV_SEED + 10000 * repeat + 100 * fold + inner_no,
        )
        columns = FEATURES_BY_LAYER[layer]
        prep = DesignPreprocessor(layer)
        try:
            X_fit = prep.fit_transform(X.iloc[stop_train][columns])
            X_stop = prep.transform(X.iloc[stop_eval][columns])
            X_valid = prep.transform(X.iloc[inner_valid][columns])
        except Exception as exc:
            failures.append(f"preprocessor:{type(exc).__name__}:{exc}")
            continue
        y_fit = y[stop_train]
        y_stop = y[stop_eval]
        y_valid = y[inner_valid]
        for params in XGB_GRID:
            key = tuple(sorted(params.items()))
            try:
                model = xgb_candidate(params, early_stopping=True, seed=PHASE2A_CV_SEED)
                model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
                prediction = np.asarray(model.predict(X_valid), dtype=float)
                if not np.isfinite(prediction).all():
                    raise FloatingPointError("Non-finite inner prediction.")
                scores[key].append(metrics(y_valid, prediction)["RMSE"])
                best_iterations.append(int(getattr(model, "best_iteration", params["n_estimators"] - 1)))
            except Exception as exc:
                scores[key].append(np.nan)
                failures.append(f"candidate:{type(exc).__name__}:{exc}")
    params, score = choose_xgb_candidate(scores, params_by_key)
    return {
        "params": params,
        "inner_mean_RMSE": score,
        "inner_failures": len(failures),
        "inner_failure_examples": failures[:3],
        "inner_best_iteration_mean": float(np.mean(best_iterations)) if best_iterations else np.nan,
    }


def run_xgb(X: pd.DataFrame, y: np.ndarray, splits: list[dict]) -> dict:
    n = len(y)
    all_rows = []
    summary = {}
    oof = {layer: np.full((n, OUTER_REPEATS), np.nan) for layer in ["M0-P", "M1-P"]}
    chosen = {layer: [] for layer in ["M0-P", "M1-P"]}
    outer_failures = {layer: 0 for layer in ["M0-P", "M1-P"]}
    inner_failure_count = {layer: 0 for layer in ["M0-P", "M1-P"]}
    for layer in ["M0-P", "M1-P"]:
        for split in splits:
            selected = inner_select_xgb(layer, X, y, split["train"], split["repeat"], split["fold"])
            columns = FEATURES_BY_LAYER[layer]
            prep = DesignPreprocessor(layer)
            status = "PASS"
            failure_detail = ""
            try:
                X_train = prep.fit_transform(X.iloc[split["train"]][columns])
                X_test = prep.transform(X.iloc[split["test"]][columns])
                model = xgb_candidate(selected["params"], early_stopping=False, seed=PHASE2A_CV_SEED)
                model.fit(X_train, y[split["train"]], verbose=False)
                prediction = np.asarray(model.predict(X_test), dtype=float)
                if not np.isfinite(prediction).all():
                    raise FloatingPointError("Non-finite outer prediction.")
                fold_metrics = metrics(y[split["test"]], prediction)
                oof[layer][split["test"], split["repeat"] - 1] = prediction
            except Exception as exc:
                outer_failures[layer] += 1
                status = "FAIL"
                failure_detail = f"{type(exc).__name__}:{exc}"
                fold_metrics = {metric: np.nan for metric in METRICS}
            inner_failure_count[layer] += selected["inner_failures"]
            chosen[layer].append(selected)
            add_record(
                all_rows,
                record_type="outer_fold",
                model_role="C0" if layer == "M0-P" else "C1",
                model_layer=layer,
                repeat=split["repeat"],
                fold=split["fold"],
                outer_split_id=split["outer_split_id"],
                train_N=len(split["train"]),
                test_N=len(split["test"]),
                RMSE=fold_metrics["RMSE"],
                MAE=fold_metrics["MAE"],
                R2=fold_metrics["R2"],
                CITL=fold_metrics["CITL"],
                calibration_slope=fold_metrics["calibration_slope"],
                chosen_hyperparameters=json.dumps(selected["params"], sort_keys=True),
                inner_mean_RMSE=selected["inner_mean_RMSE"],
                inner_failures=selected["inner_failures"],
                inner_best_iteration_mean=selected["inner_best_iteration_mean"],
                fit_status=status,
                failure_detail=failure_detail,
                validation_engine="nested_5x3_outer_5_inner_xgb_early_stop_inner_only",
                seed=PHASE2A_CV_SEED,
            )
        averaged = np.nanmean(oof[layer], axis=1)
        stable = outer_failures[layer] / len(splits) <= 0.10 and np.isfinite(averaged).all()
        summary[layer] = metrics(y, averaged) if np.isfinite(averaged).all() else {metric: np.nan for metric in METRICS}
        ci = metric_ci(y, averaged, PHASE2A_OOF_BOOTSTRAP_B, PHASE2A_OOF_BOOTSTRAP_SEED + (2 if layer == "M0-P" else 3)) if np.isfinite(averaged).all() else {metric: (np.nan, np.nan) for metric in METRICS}
        for metric in METRICS:
            fold_values = [row[metric] for row in all_rows if row.get("model_layer") == layer and row.get("record_type") == "outer_fold"]
            finite_fold = np.asarray(fold_values, dtype=float)
            finite_fold = finite_fold[np.isfinite(finite_fold)]
            add_record(
                all_rows,
                record_type="oof_summary",
                model_role="C0" if layer == "M0-P" else "C1",
                model_layer=layer,
                metric=metric,
                point_estimate=summary[layer][metric],
                ci_lower=ci[metric][0],
                ci_upper=ci[metric][1],
                mean_outer_fold=float(np.mean(finite_fold)) if len(finite_fold) else np.nan,
                sd_outer_fold=float(np.std(finite_fold, ddof=1)) if len(finite_fold) > 1 else np.nan,
                n_outer_folds=len(finite_fold),
                outer_failures=outer_failures[layer],
                inner_failures=inner_failure_count[layer],
                N=n,
                validation_engine="pooled_averaged_OOF_nested_CV",
                resampling_B=PHASE2A_OOF_BOOTSTRAP_B,
                seed=PHASE2A_OOF_BOOTSTRAP_SEED,
                stable=stable,
                notes="Inner early stopping used only an inner-training holdout; outer test data were not used.",
            )
    return {
        "rows": all_rows,
        "summary": summary,
        "oof": {layer: np.nanmean(oof[layer], axis=1) for layer in ["M0-P", "M1-P"]},
        "chosen": chosen,
        "outer_failures": outer_failures,
        "stable": {layer: outer_failures[layer] / len(splits) <= 0.10 and np.isfinite(np.nanmean(oof[layer], axis=1)).all() for layer in ["M0-P", "M1-P"]},
    }


def incremental_rows(ols: dict, en: dict, xgb_result: dict, y: np.ndarray) -> list[dict]:
    rows = []
    family_specs = [
        ("OLS", ols["corrected"]["M0-P"], ols["corrected"]["M1-P"], ols["delta_bootstrap"], "paired_bootstrap_optimism_corrected"),
        ("ElasticNet", en["summary"]["M0-P"], en["summary"]["M1-P"], None, "paired_averaged_OOF_bootstrap"),
        ("XGBoost", xgb_result["summary"]["M0-P"], xgb_result["summary"]["M1-P"], None, "paired_averaged_OOF_bootstrap"),
    ]
    for family, m0, m1, precomputed, engine in family_specs:
        if precomputed is None:
            p0 = en["oof"]["M0-P"] if family == "ElasticNet" else xgb_result["oof"]["M0-P"]
            p1 = en["oof"]["M1-P"] if family == "ElasticNet" else xgb_result["oof"]["M1-P"]
            point_metrics = {metric: m1[metric] - m0[metric] for metric in METRICS}
            ci = paired_delta_ci(y, p0, p1, PHASE2A_OOF_BOOTSTRAP_B, PHASE2A_OOF_BOOTSTRAP_SEED + (10 if family == "ElasticNet" else 20))
        else:
            point_metrics = {metric: m1[metric] - m0[metric] for metric in METRICS}
            ci = {
                metric: (
                    float(np.nanpercentile(values, 2.5)) if len(values) else np.nan,
                    float(np.nanpercentile(values, 97.5)) if len(values) else np.nan,
                )
                for metric, values in precomputed.items()
            }
        for metric in ["RMSE", "MAE", "R2"]:
            point = point_metrics[metric]
            lower, upper = ci[metric]
            if metric in ["RMSE", "MAE"]:
                favorable = point < 0
                clearly = upper < 0
            else:
                favorable = point > 0
                clearly = lower > 0
            status = "POSITIVE" if clearly else ("UNCERTAIN" if favorable else "NONE")
            rows.append(
                {
                    "model_family": family,
                    "comparison": "M1-P_minus_M0-P",
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "direction_of_improvement": "negative" if metric in ["RMSE", "MAE"] else "positive",
                    "M1_INTERNAL_INCREMENT": status,
                    "validation_engine": engine,
                    "resampling_B": OLS_BOOTSTRAP_B if family == "OLS" else PHASE2A_OOF_BOOTSTRAP_B,
                    "seed": OLS_BOOTSTRAP_SEED if family == "OLS" else PHASE2A_OOF_BOOTSTRAP_SEED,
                    "N": len(y),
                    "notes": "Paired within model family; model-CI overlap was not used as the decision rule.",
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2A HRS internal validation")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if ALLOW_ELSA_EVALUATION:
        fail("ELSA evaluation is disabled by the Phase 2A code guard.")
    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    phase2a = load_module("phase2a_reconstruction", project_dir / "78_PHASE2A_BUILD_ANALYTIC_DATA.py")
    data = phase2a.build_hrs_dataset(project_dir, raw_root)
    X = data["X"]
    y = data["y"]
    if len(y) != 973:
        fail(f"Phase 2A requires HRS N=973, got {len(y)}")
    splits = outer_splits(len(y))
    write_split_manifest(project_dir / "69_RESAMPLING_SPLIT_MANIFEST.csv", splits, args.overwrite)

    started = time.time()
    print("PHASE2A_OLS_START")
    ols_result = run_ols(X, y)
    pd.DataFrame(ols_result["rows"]).to_csv(project_dir / "70_OLS_BOOTSTRAP_INTERNAL_VALIDATION.csv", index=False, encoding="utf-8-sig")
    print(f"PHASE2A_OLS_COMPLETE|SECONDS={time.time() - started:.1f}")

    started = time.time()
    print("PHASE2A_ELASTIC_NET_START")
    en_result = run_en(X, y, splits)
    pd.DataFrame(en_result["rows"]).to_csv(project_dir / "71_ELASTIC_NET_NESTED_CV_RESULTS.csv", index=False, encoding="utf-8-sig")
    print(f"PHASE2A_ELASTIC_NET_COMPLETE|SECONDS={time.time() - started:.1f}")

    started = time.time()
    print("PHASE2A_XGBOOST_START")
    xgb_result = run_xgb(X, y, splits)
    pd.DataFrame(xgb_result["rows"]).to_csv(project_dir / "72_XGBOOST_NESTED_CV_RESULTS.csv", index=False, encoding="utf-8-sig")
    print(f"PHASE2A_XGBOOST_COMPLETE|SECONDS={time.time() - started:.1f}")

    incremental = incremental_rows(ols_result, en_result, xgb_result, y)
    pd.DataFrame(incremental).to_csv(project_dir / "73_INTERNAL_INCREMENTAL_COMPARISONS.csv", index=False, encoding="utf-8-sig")

    print(
        "PHASE2A_INTERNAL_VALIDATION_COMPLETE|"
        f"OLS_STABLE={ols_result['stable']}|"
        f"ELASTIC_NET_STABLE={all(en_result['stable'].values())}|"
        f"XGBOOST_STABLE={all(xgb_result['stable'].values())}|"
        f"XGB_OUTER_FAILURES={xgb_result['outer_failures']}"
    )
    print(f"OUTPUT_DIR={project_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
