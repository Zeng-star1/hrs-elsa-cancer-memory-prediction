#!/usr/bin/env python3
"""Phase 2C frozen secondary binary analysis.

This script reconstructs the already locked HRS/ELSA analytic cohorts in
memory, tunes only the permitted binary models in HRS, and applies the final
HRS fits to ELSA without ELSA tuning.  Participant identifiers, predictions,
bootstrap indices, and residuals are never written.  Only aggregate files
92--95 are created by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\\.")


PROJECT_NAME = "PHASE0_HRS_ELSA_POSTCANCER_COGNITION_20261010"
CV_SEED = 20261012
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261014
OUTER_REPEATS = 3
OUTER_FOLDS = 5
INNER_FOLDS = 5
TIE_TOLERANCE = 1e-12
THRESHOLD_PROBABILITY = 0.50
DCA_THRESHOLDS = np.arange(0.10, 0.5001, 0.05)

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
FEATURES_BY_LAYER = {"M0-P": M0_P, "M1-P": M1_P}
CONTINUOUS_BY_LAYER = {
    "M0-P": ["age_at_L", "memory_at_L", "CESD", "multimorbidity_count"],
    "M1-P": [
        "age_at_L",
        "memory_at_L",
        "CESD",
        "multimorbidity_count",
        "nearest_pre_cancer_memory",
        "pre_cancer_memory_slope",
    ],
}
BINARY = ["sex", "self_rated_health_fair_or_worse", "mobility_any_difficulty"]
EDUCATION = ["harmonized_education"]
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
    raise RuntimeError("The locked XGBoost classification grid is not 64 combinations.")

ROLE_INFO = {
    "D0": ("ElasticNetLogistic", "M0-P"),
    "D1": ("ElasticNetLogistic", "M1-P"),
    "E0": ("XGBoostClassifier", "M0-P"),
    "E1": ("XGBoostClassifier", "M1-P"),
}
FAMILY_PAIRS = {
    "ElasticNetLogistic": ("D0", "D1"),
    "XGBoostClassifier": ("E0", "E1"),
}
BINARY_METRICS = [
    "AUROC",
    "AUPRC",
    "Brier",
    "calibration_intercept",
    "calibration_slope",
    "sensitivity",
    "specificity",
    "PPV",
    "NPV",
    "F1",
]
PRIMARY_INCREMENT_METRICS = ["AUROC", "AUPRC", "Brier"]


class Phase2CBlocked(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_module(name: str, path: Path):
    if not path.exists():
        fail(f"Required historical script is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        fail(f"Could not load historical script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, frame: pd.DataFrame, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Refusing to overwrite existing output without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def verify_frozen_artifacts(project_dir: Path) -> dict[str, str]:
    """Read-only guard for the Phase 2A model lock and all eight artifacts."""
    lock_path = project_dir / "74_FINAL_HRS_MODEL_LOCK.csv"
    manifest_path = project_dir / "75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv"
    expected = {
        "74_FINAL_HRS_MODEL_LOCK.csv": "2337ce1192d0313c5d60fbd7d921cf5a2904581c62286762598b029c58500720",
        "75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv": "6e6fa86182d8c6ed33b4ab84989abb4616631e450c1cbea2aa58068f8b4197fe",
    }
    for path in [lock_path, manifest_path]:
        if not path.exists() or sha256_file(path) != expected[path.name]:
            raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", f"Frozen lock drifted: {path}")
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    if len(manifest) != 8:
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", "Frozen artifact manifest does not contain eight artifacts.")
    actual: dict[str, str] = {str(lock_path): sha256_file(lock_path), str(manifest_path): sha256_file(manifest_path)}
    for row in manifest.itertuples(index=False):
        path = Path(str(row.artifact_path)).resolve()
        if not path.exists() or sha256_file(path) != str(row.sha256):
            raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", f"Frozen model artifact drifted or is missing: {path}")
        actual[str(path)] = sha256_file(path)
    return actual


def frozen_threshold(project_dir: Path, cohort: str) -> tuple[float, int]:
    table = pd.read_csv(project_dir / "22_PREFERRED_PHENOTYPE_FUNNEL.csv", encoding="utf-8-sig")
    row = table[(table["cohort"] == cohort) & (table["stage"] == "decline_0_5_SD_event_N")]
    if len(row) != 1:
        fail(f"Frozen binary threshold row is not unique for {cohort}.")
    match = re.search(r"threshold=([-+0-9.eE]+)", str(row.iloc[0]["definition"]))
    if not match:
        fail(f"Frozen binary threshold is not parseable for {cohort}.")
    return float(match.group(1)), int(row.iloc[0]["N"])


def build_hrs_dataset(project_dir: Path, raw_root: Path, phase2a_builder) -> dict:
    data = phase2a_builder.build_hrs_dataset(project_dir, raw_root)
    threshold, frozen_events = frozen_threshold(project_dir, "HRS")
    if len(data["y"]) != 973 or int(data["decline_event"].sum()) != frozen_events or frozen_events != 338:
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", "HRS binary endpoint reconstruction did not reproduce 338/973.")
    data["decline_threshold"] = threshold
    data["frozen_events"] = frozen_events
    return data


def build_elsa_dataset(project_dir: Path, raw_root: Path, phase2b_module) -> dict:
    phase0f = load_module("phase0f_locked_for_phase2c_binary", project_dir / "26_PHASE0F_AGGREGATE_AUDIT.py")
    phase1arm = load_module("phase1arm_locked_for_phase2c_binary", project_dir / "46_PHASE1ARM_AUDIT.py")
    try:
        data = phase2b_module.build_elsa_dataset(project_dir, raw_root, phase0f, phase1arm)
    except Exception as exc:
        if isinstance(exc, getattr(phase2b_module, "Phase2BBlocked", ())):
            raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", str(exc)) from exc
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", f"ELSA reconstruction failed: {type(exc).__name__}: {exc}") from exc
    threshold, frozen_events = frozen_threshold(project_dir, "ELSA")
    observed_index = data["observed_index"]
    change = pd.to_numeric(data["elsa"]["info"].loc[observed_index, "decline_change"], errors="coerce").to_numpy(dtype=float)
    event = (change <= threshold).astype(int)
    if len(data["y"]) != 454 or int(event.sum()) != frozen_events or frozen_events != 166:
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", "ELSA binary endpoint reconstruction did not reproduce 166/454.")
    data["decline_event"] = event
    data["decline_threshold"] = threshold
    data["frozen_events"] = frozen_events
    return data


class DesignPreprocessor:
    """The Phase 2A manual design, refit only on each HRS training subset."""

    def __init__(self, layer: str):
        self.layer = layer
        self.continuous = CONTINUOUS_BY_LAYER[layer]
        self.binary = BINARY
        self.parameters: dict[str, float] = {}
        self.feature_names = self.continuous + self.binary + ["harmonized_education_2", "harmonized_education_3"]
        self.fitted = False

    @staticmethod
    def _num(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce")

    @staticmethod
    def _mode(series: pd.Series, allowed: list[float]) -> float:
        values = pd.to_numeric(series, errors="coerce")
        values = values.where(values.isin(allowed)).dropna()
        if values.empty:
            raise ValueError("No valid value is available for a binary/categorical imputation parameter.")
        counts = values.value_counts()
        maximum = counts.max()
        return float(sorted(float(x) for x in counts[counts == maximum].index)[0])

    def fit(self, frame: pd.DataFrame):
        for name in self.continuous:
            values = self._num(frame[name]).replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                raise ValueError(f"No valid training values for {name}.")
            self.parameters[name] = float(values.median())
        for name in self.binary:
            self.parameters[name] = self._mode(frame[name], [0.0, 1.0])
        self.parameters["harmonized_education"] = self._mode(frame["harmonized_education"], [1.0, 2.0, 3.0])
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("DesignPreprocessor is not fitted.")
        columns = []
        for name in self.continuous:
            values = self._num(frame[name]).replace([np.inf, -np.inf], np.nan).fillna(self.parameters[name])
            columns.append(values.to_numpy(dtype=float))
        for name in self.binary:
            values = self._num(frame[name]).where(self._num(frame[name]).isin([0.0, 1.0]))
            columns.append(values.fillna(self.parameters[name]).to_numpy(dtype=float))
        education = self._num(frame["harmonized_education"]).where(self._num(frame["harmonized_education"]).isin([1.0, 2.0, 3.0]))
        education = education.fillna(self.parameters["harmonized_education"]).to_numpy(dtype=float)
        columns.extend([(education == 2.0).astype(float), (education == 3.0).astype(float)])
        transformed = np.column_stack(columns)
        if not np.isfinite(transformed).all():
            raise FloatingPointError("Manual binary design contains a non-finite value.")
        return transformed


class FrozenPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, fitted_preprocessor):
        self.fitted_preprocessor = fitted_preprocessor

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.fitted_preprocessor.transform(X)


def make_en_preprocessor(layer: str) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "continuous",
                Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())]),
                CONTINUOUS_BY_LAYER[layer],
            ),
            (
                "binary",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True))]),
                BINARY,
            ),
            (
                "education",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        (
                            "onehot",
                            OneHotEncoder(categories=[[1.0, 2.0, 3.0]], drop="first", handle_unknown="ignore", sparse_output=False, dtype=float),
                        ),
                    ]
                ),
                EDUCATION,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def make_en_pipeline(layer: str, alpha_mix: float, lambda_value: float, seed: int, frozen_preprocessor=None) -> Pipeline:
    preprocessor = frozen_preprocessor if frozen_preprocessor is not None else make_en_preprocessor(layer)
    model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=float(alpha_mix),
        C=float(1.0 / max(lambda_value, 1e-12)),
        fit_intercept=True,
        max_iter=100000,
        tol=1e-5,
        class_weight=None,
        random_state=seed,
        n_jobs=1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def logistic_lambda_max(Xt: np.ndarray, y: np.ndarray) -> float:
    p0 = float(np.mean(y))
    value = float(np.max(np.abs(np.asarray(Xt, dtype=float).T @ (np.asarray(y, dtype=float) - p0))) / max(len(y), 1))
    return max(value, 1e-8)


def fit_en_candidate(layer: str, X_train: pd.DataFrame, y_train: np.ndarray, X_valid: pd.DataFrame, alpha_mix: float, lambda_value: float, seed: int, fitted_preprocessor=None):
    if fitted_preprocessor is None:
        pipeline = make_en_pipeline(layer, alpha_mix, lambda_value, seed)
    else:
        pipeline = make_en_pipeline(layer, alpha_mix, lambda_value, seed, FrozenPreprocessor(fitted_preprocessor))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(X_train, y_train)
    prediction = np.asarray(pipeline.predict_proba(X_valid)[:, 1], dtype=float)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Elastic Net logistic generated non-finite probabilities.")
    return pipeline, prediction, len(caught), [str(w.message) for w in caught]


def xgb_candidate(params: dict, seed: int) -> XGBClassifier:
    return XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )


def outer_splits(n: int) -> list[dict]:
    result = []
    for repeat in range(1, OUTER_REPEATS + 1):
        splitter = KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=CV_SEED + repeat - 1)
        for fold, (train, test) in enumerate(splitter.split(np.arange(n)), start=1):
            result.append({
                "repeat": repeat,
                "fold": fold,
                "outer_split_id": f"R{repeat}F{fold}",
                "train": np.asarray(train, dtype=int),
                "test": np.asarray(test, dtype=int),
            })
    return result


def inner_splits(outer_train: np.ndarray, repeat: int, fold: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=CV_SEED + 1000 * repeat + fold)
    local = np.arange(len(outer_train))
    return [(outer_train[train], outer_train[test]) for train, test in splitter.split(local)]


def full_inner_splits(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=CV_SEED + 999)
    return [(np.asarray(train, dtype=int), np.asarray(test, dtype=int)) for train, test in splitter.split(np.arange(n))]


def choose_en(scores: dict[tuple[float, float], list[float]]) -> tuple[float, float, float, int]:
    candidates = []
    for (alpha, ratio), values in scores.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == INNER_FOLDS:
            candidates.append((float(np.mean(finite)), alpha, ratio))
    if not candidates:
        raise ValueError("No Elastic Net logistic inner candidate completed.")
    best = min(x[0] for x in candidates)
    tied = [x for x in candidates if x[0] <= best + TIE_TOLERANCE]
    tied.sort(key=lambda x: (EN_ALPHA_GRID.index(x[1]), -x[2]))
    score, alpha, ratio = tied[0]
    failures = sum(len(np.asarray(v)[~np.isfinite(np.asarray(v, dtype=float))]) for v in scores.values())
    return float(alpha), float(ratio), float(score), int(failures)


def inner_select_en(X: pd.DataFrame, y: np.ndarray, train_indices: np.ndarray, repeat: int | None, fold: int | None) -> dict:
    splits = full_inner_splits(len(train_indices)) if repeat is None else inner_splits(train_indices, repeat, fold)
    scores = {(alpha, ratio): [] for alpha in EN_ALPHA_GRID for ratio in EN_LAMBDA_RATIOS}
    warning_count = 0
    for inner_train, inner_valid in splits:
        if repeat is None:
            global_train, global_valid = train_indices[inner_train], train_indices[inner_valid]
        else:
            global_train, global_valid = inner_train, inner_valid
        X_train = X.iloc[global_train]
        X_valid = X.iloc[global_valid]
        y_train = y[global_train]
        y_valid = y[global_valid]
        probe = make_en_preprocessor("M0-P")
        # The layer-specific probe is created below inside the candidate loop;
        # this branch is replaced for M1 by the caller through layer argument.
        del probe
        raise RuntimeError("inner_select_en requires the layer-specific adapter")


def inner_select_en_layer(layer: str, X: pd.DataFrame, y: np.ndarray, train_indices: np.ndarray, repeat: int | None, fold: int | None) -> dict:
    splits = full_inner_splits(len(train_indices)) if repeat is None else inner_splits(train_indices, repeat, fold)
    scores = {(alpha, ratio): [] for alpha in EN_ALPHA_GRID for ratio in EN_LAMBDA_RATIOS}
    warning_count = 0
    for inner_train, inner_valid in splits:
        if repeat is None:
            global_train, global_valid = train_indices[inner_train], train_indices[inner_valid]
        else:
            global_train, global_valid = inner_train, inner_valid
        columns = FEATURES_BY_LAYER[layer]
        X_train = X.iloc[global_train][columns]
        X_valid = X.iloc[global_valid][columns]
        y_train = y[global_train]
        y_valid = y[global_valid]
        probe = make_en_preprocessor(layer)
        try:
            Xt = np.asarray(probe.fit_transform(X_train, y_train), dtype=float)
            lam_max = logistic_lambda_max(Xt, y_train)
        except Exception:
            for key in scores:
                scores[key].append(np.nan)
            continue
        for alpha in EN_ALPHA_GRID:
            for ratio in EN_LAMBDA_RATIOS:
                try:
                    _, prediction, warning_n, _ = fit_en_candidate(
                        layer, X_train, y_train, X_valid, alpha, lam_max * ratio, CV_SEED, fitted_preprocessor=probe
                    )
                    warning_count += warning_n
                    scores[(alpha, ratio)].append(log_loss(y_valid, np.clip(prediction, 1e-7, 1 - 1e-7), labels=[0, 1]))
                except Exception:
                    scores[(alpha, ratio)].append(np.nan)
    alpha, ratio, score, failures = choose_en(scores)
    return {
        "alpha_mix": alpha,
        "lambda_ratio": ratio,
        "inner_mean_logloss": score,
        "inner_failures": failures,
        "inner_warning_count": warning_count,
    }


def choose_xgb(scores: dict[tuple, list[float]], params_by_key: dict[tuple, dict]) -> tuple[dict, float, int]:
    candidates = []
    for key, values in scores.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == INNER_FOLDS:
            candidates.append((float(np.mean(finite)), params_by_key[key]))
    if not candidates:
        raise ValueError("No XGBoost classifier inner candidate completed.")
    best = min(x[0] for x in candidates)
    tied = [x for x in candidates if x[0] <= best + TIE_TOLERANCE]
    tied.sort(key=lambda x: (int(x[1]["max_depth"]), int(x[1]["n_estimators"]), -float(x[1]["learning_rate"]), int(x[1]["min_child_weight"]), -float(x[1]["subsample"]), -float(x[1]["colsample_bytree"])))
    score, params = tied[0]
    failures = sum(len(np.asarray(v)[~np.isfinite(np.asarray(v, dtype=float))]) for v in scores.values())
    return dict(params), float(score), int(failures)


def inner_select_xgb_layer(layer: str, X: pd.DataFrame, y: np.ndarray, train_indices: np.ndarray, repeat: int | None, fold: int | None) -> dict:
    splits = full_inner_splits(len(train_indices)) if repeat is None else inner_splits(train_indices, repeat, fold)
    params_by_key = {tuple(sorted(params.items())): params for params in XGB_GRID}
    scores = {key: [] for key in params_by_key}
    for inner_train, inner_valid in splits:
        if repeat is None:
            global_train, global_valid = train_indices[inner_train], train_indices[inner_valid]
        else:
            global_train, global_valid = inner_train, inner_valid
        columns = FEATURES_BY_LAYER[layer]
        try:
            prep = DesignPreprocessor(layer).fit(X.iloc[global_train][columns])
            X_train = prep.transform(X.iloc[global_train][columns])
            X_valid = prep.transform(X.iloc[global_valid][columns])
            y_train = y[global_train]
            y_valid = y[global_valid]
        except Exception:
            for key in scores:
                scores[key].append(np.nan)
            continue
        for key, params in params_by_key.items():
            try:
                model = xgb_candidate(params, CV_SEED)
                model.fit(X_train, y_train)
                prediction = np.asarray(model.predict_proba(X_valid)[:, 1], dtype=float)
                if not np.isfinite(prediction).all():
                    raise FloatingPointError("Non-finite XGBoost classifier probability.")
                scores[key].append(log_loss(y_valid, np.clip(prediction, 1e-7, 1 - 1e-7), labels=[0, 1]))
            except Exception:
                scores[key].append(np.nan)
    params, score, failures = choose_xgb(scores, params_by_key)
    return {
        "params": params,
        "inner_mean_logloss": score,
        "inner_failures": failures,
    }


def fit_final_model(family: str, layer: str, X: pd.DataFrame, y: np.ndarray, train_indices: np.ndarray, selected: dict):
    columns = FEATURES_BY_LAYER[layer]
    X_train = X.iloc[train_indices][columns]
    y_train = y[train_indices]
    if family == "ElasticNetLogistic":
        probe = make_en_preprocessor(layer)
        Xt = np.asarray(probe.fit_transform(X_train, y_train), dtype=float)
        lambda_value = logistic_lambda_max(Xt, y_train) * float(selected["lambda_ratio"])
        pipeline = make_en_pipeline(layer, selected["alpha_mix"], lambda_value, CV_SEED)
        pipeline.fit(X_train, y_train)
        return {"model": pipeline, "preprocessor": None, "selected": {**selected, "lambda_value": lambda_value}}
    prep = DesignPreprocessor(layer).fit(X_train)
    model = xgb_candidate(selected["params"], CV_SEED)
    model.fit(prep.transform(X_train), y_train)
    return {"model": model, "preprocessor": prep, "selected": selected}


def predict_model(fitted: dict, family: str, layer: str, X: pd.DataFrame) -> np.ndarray:
    columns = FEATURES_BY_LAYER[layer]
    if family == "ElasticNetLogistic":
        prediction = np.asarray(fitted["model"].predict_proba(X[columns])[:, 1], dtype=float)
    else:
        prediction = np.asarray(fitted["model"].predict_proba(fitted["preprocessor"].transform(X[columns]))[:, 1], dtype=float)
    if not np.isfinite(prediction).all() or (prediction < 0).any() or (prediction > 1).any():
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", f"Non-finite or out-of-range probabilities for {family}/{layer}.")
    return prediction


def nested_internal(X: pd.DataFrame, y: np.ndarray, splits: list[dict]) -> dict:
    n = len(y)
    outputs = {}
    for family in ["ElasticNetLogistic", "XGBoostClassifier"]:
        for layer in ["M0-P", "M1-P"]:
            role = next(role for role, item in ROLE_INFO.items() if item == (family, layer))
            oof = np.full((n, OUTER_REPEATS), np.nan, dtype=float)
            selected_rows = []
            outer_failures = 0
            for split in splits:
                try:
                    if family == "ElasticNetLogistic":
                        selected = inner_select_en_layer(layer, X, y, split["train"], split["repeat"], split["fold"])
                        fitted = fit_final_model(family, layer, X, y, split["train"], selected)
                    else:
                        selected = inner_select_xgb_layer(layer, X, y, split["train"], split["repeat"], split["fold"])
                        fitted = fit_final_model(family, layer, X, y, split["train"], selected)
                    prediction = predict_model(fitted, family, layer, X.iloc[split["test"]])
                    oof[split["test"], split["repeat"] - 1] = prediction
                    status = "PASS"
                    failure_detail = ""
                except Exception as exc:
                    outer_failures += 1
                    status = "FAIL"
                    failure_detail = f"{type(exc).__name__}:{exc}"
                    selected = {"inner_failures": np.nan, "inner_mean_logloss": np.nan}
                selected_rows.append({
                    "outer_split_id": split["outer_split_id"],
                    "repeat": split["repeat"],
                    "fold": split["fold"],
                    "fit_status": status,
                    "failure_detail": failure_detail,
                    **selected,
                })
            if outer_failures or not np.isfinite(oof).all():
                stable = False
                pooled = np.full(n, np.nan)
            else:
                stable = True
                pooled = np.mean(oof, axis=1)
            outputs[role] = {
                "family": family,
                "layer": layer,
                "oof": pooled,
                "outer_failures": outer_failures,
                "stable": stable,
                "selected_rows": selected_rows,
            }
    if not all(item["stable"] for item in outputs.values()):
        detail = "; ".join(f"{role}={item['outer_failures']}" for role, item in outputs.items())
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", f"Binary nested validation was unstable: {detail}")
    return outputs


def fit_locked_hrs_models(X: pd.DataFrame, y: np.ndarray) -> dict[str, dict]:
    models = {}
    full_indices = np.arange(len(y), dtype=int)
    for family in ["ElasticNetLogistic", "XGBoostClassifier"]:
        for layer in ["M0-P", "M1-P"]:
            role = next(role for role, item in ROLE_INFO.items() if item == (family, layer))
            if family == "ElasticNetLogistic":
                selected = inner_select_en_layer(layer, X, y, full_indices, None, None)
            else:
                selected = inner_select_xgb_layer(layer, X, y, full_indices, None, None)
            models[role] = fit_final_model(family, layer, X, y, full_indices, selected)
            models[role]["family"] = family
            models[role]["layer"] = layer
    return models


def calibration_values(y: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(prediction, dtype=float)
    if len(np.unique(y)) < 2 or len(np.unique(p)) < 2:
        return np.nan, np.nan
    logit = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000).fit(logit.reshape(-1, 1), y)
        return float(model.intercept_[0]), float(model.coef_[0, 0])
    except Exception:
        return np.nan, np.nan


def classification_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(prediction, dtype=float)
    thresholded = p >= THRESHOLD_PROBABILITY
    positive = y == 1
    negative = y == 0
    tp = int(np.sum(thresholded & positive))
    tn = int(np.sum(~thresholded & negative))
    fp = int(np.sum(thresholded & negative))
    fn = int(np.sum(~thresholded & positive))
    intercept, slope = calibration_values(y, p)
    return {
        "AUROC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "AUPRC": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "Brier": float(brier_score_loss(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "PPV": float(tp / (tp + fp)) if tp + fp else np.nan,
        "NPV": float(tn / (tn + fn)) if tn + fn else np.nan,
        "F1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else np.nan,
    }


def bootstrap_metric_arrays(y: np.ndarray, predictions: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    arrays = {role: {metric: np.full(len(indices), np.nan, dtype=float) for metric in BINARY_METRICS} for role in predictions}
    for b, idx in enumerate(indices):
        for role, prediction in predictions.items():
            values = classification_metrics(y[idx], prediction[idx])
            for metric in BINARY_METRICS:
                arrays[role][metric][b] = values[metric]
    return arrays


def ci(values: np.ndarray) -> tuple[float, float, int, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.nan, np.nan, 0, len(values)
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)), int(len(finite)), int(len(values) - len(finite))


def mode_parameter_summary(rows: list[dict], family: str) -> tuple[str, int]:
    if family == "ElasticNetLogistic":
        values = [json.dumps({"alpha_mix": r.get("alpha_mix"), "lambda_ratio": r.get("lambda_ratio")}, sort_keys=True) for r in rows if r.get("fit_status") == "PASS"]
    else:
        values = [json.dumps(r.get("params"), sort_keys=True) for r in rows if r.get("fit_status") == "PASS"]
    if not values:
        return "NA", 0
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return value, len(counts)


def metric_rows(cohort: str, evaluation: str, y: np.ndarray, predictions: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], metadata: dict[str, dict], output_type: str) -> pd.DataFrame:
    rows = []
    for role, prediction in predictions.items():
        family, layer = ROLE_INFO[role]
        point = classification_metrics(y, prediction)
        selected = metadata.get(role, {})
        for metric in BINARY_METRICS:
            lower, upper, valid, failures = ci(arrays[role][metric])
            rows.append({
                "cohort": cohort,
                "evaluation": evaluation,
                "output_type": output_type,
                "model_role": role,
                "model_family": family,
                "model_layer": layer,
                "N": int(len(y)),
                "event_N": int(np.sum(y)),
                "event_rate": float(np.mean(y)),
                "metric": metric,
                "point_estimate": point[metric],
                "ci_lower": lower,
                "ci_upper": upper,
                "bootstrap_B": BOOTSTRAP_B,
                "valid_replicate_N": valid,
                "failure_replicate_N": failures,
                "outer_failure_N": selected.get("outer_failures", 0),
                "inner_failure_total": selected.get("inner_failure_total", np.nan),
                "selected_hyperparameter_mode": selected.get("selected_hyperparameter_mode", "HRS-only nested tuning"),
                "selected_hyperparameter_unique_N": selected.get("selected_hyperparameter_unique_N", np.nan),
                "stability": selected.get("stability", "LOCKED_EXTERNAL" if cohort == "ELSA" else "STABLE"),
                "threshold_probability": THRESHOLD_PROBABILITY,
                "notes": "Participant-level predictions remained in memory; threshold metrics are secondary and no ELSA threshold optimization was used." if metric in {"sensitivity", "specificity", "PPV", "NPV", "F1"} else "Within-cohort standardized substantial memory decline; cohort-specific frozen threshold was used to define y.",
            })
    return pd.DataFrame(rows)


def increment_rows(cohort: str, evaluation: str, y: np.ndarray, predictions: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for family, (m0, m1) in FAMILY_PAIRS.items():
        p0 = classification_metrics(y, predictions[m0])
        p1 = classification_metrics(y, predictions[m1])
        for metric in PRIMARY_INCREMENT_METRICS:
            delta_values = arrays[m1][metric] - arrays[m0][metric]
            lower, upper, valid, failures = ci(delta_values)
            favorable = delta_values > 0 if metric in {"AUROC", "AUPRC"} else delta_values < 0
            point = float(p1[metric] - p0[metric])
            direction = "FAVORABLE" if (point > 0 if metric in {"AUROC", "AUPRC"} else point < 0) else ("ADVERSE" if point != 0 else "NO_CHANGE")
            rows.append({
                "cohort": cohort,
                "evaluation": evaluation,
                "model_family": family,
                "comparison": "M1-P_minus_M0-P",
                "metric": metric,
                "point_estimate": point,
                "ci_lower": lower,
                "ci_upper": upper,
                "favorable_bootstrap_probability": float(np.mean(favorable[np.isfinite(delta_values)])) if np.isfinite(delta_values).any() else np.nan,
                "direction": direction,
                "favorable_direction": "positive" if metric in {"AUROC", "AUPRC"} else "negative",
                "paired_bootstrap_B": BOOTSTRAP_B,
                "valid_replicate_N": valid,
                "failure_replicate_N": failures,
                "N": int(len(y)),
                "notes": "M1-P minus M0-P; AUROC/AUPRC positive and Brier negative are favorable.",
            })
    return pd.DataFrame(rows)


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    classification = p >= threshold
    n = len(y)
    tp = float(np.sum(classification & (y == 1)))
    fp = float(np.sum(classification & (y == 0)))
    return tp / n - fp / n * threshold / (1.0 - threshold)


def dca_rows(cohort: str, y: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(y), size=(BOOTSTRAP_B, len(y)))
    rows = []
    cache: dict[tuple[str, float], np.ndarray] = {}
    for threshold in DCA_THRESHOLDS:
        treat_all = float(np.mean(y) - (1 - np.mean(y)) * threshold / (1 - threshold))
        for role, prediction in predictions.items():
            boot = np.asarray([net_benefit(y[idx], prediction[idx], float(threshold)) for idx in indices], dtype=float)
            cache[(role, float(threshold))] = boot
            lower, upper, valid, failures = ci(boot)
            rows.append({
                "cohort": cohort,
                "model_role": role,
                "model_family": ROLE_INFO[role][0],
                "model_layer": ROLE_INFO[role][1],
                "N": int(len(y)),
                "event_rate": float(np.mean(y)),
                "threshold_probability": float(threshold),
                "net_benefit": net_benefit(y, prediction, float(threshold)),
                "net_benefit_ci_lower": lower,
                "net_benefit_ci_upper": upper,
                "treat_all_net_benefit": treat_all,
                "treat_none_net_benefit": 0.0,
                "net_benefit_vs_treat_all": net_benefit(y, prediction, float(threshold)) - treat_all,
                "net_benefit_vs_treat_none": net_benefit(y, prediction, float(threshold)),
                "paired_bootstrap_B": BOOTSTRAP_B,
                "valid_replicate_N": valid,
                "failure_replicate_N": failures,
                "clinical_action": "higher predicted risk -> closer cognitive reassessment / geriatric evaluation",
                "dca_model_selection_allowed": False,
                "notes": "Aggregate-only DCA; no treatment withdrawal, chemotherapy discontinuation, or causal treatment-selection claim.",
            })
        for family, (m0, m1) in FAMILY_PAIRS.items():
            delta_boot = cache[(m1, float(threshold))] - cache[(m0, float(threshold))]
            delta = float(net_benefit(y, predictions[m1], float(threshold)) - net_benefit(y, predictions[m0], float(threshold)))
            lower, upper, valid, failures = ci(delta_boot)
            rows.extend([
                {
                    "cohort": cohort,
                    "model_role": f"{family}_M1_minus_M0",
                    "model_family": family,
                    "model_layer": "M1-P_minus_M0-P",
                    "N": int(len(y)),
                    "event_rate": float(np.mean(y)),
                    "threshold_probability": float(threshold),
                    "net_benefit": np.nan,
                    "net_benefit_ci_lower": np.nan,
                    "net_benefit_ci_upper": np.nan,
                    "treat_all_net_benefit": np.nan,
                    "treat_none_net_benefit": np.nan,
                    "net_benefit_vs_treat_all": np.nan,
                    "net_benefit_vs_treat_none": np.nan,
                    "paired_bootstrap_B": BOOTSTRAP_B,
                    "valid_replicate_N": valid,
                    "failure_replicate_N": failures,
                    "clinical_action": "higher predicted risk -> closer cognitive reassessment / geriatric evaluation",
                    "dca_model_selection_allowed": False,
                    "m1_minus_m0_net_benefit": delta,
                    "m1_minus_m0_ci_lower": lower,
                    "m1_minus_m0_ci_upper": upper,
                    "m1_minus_m0_direction": "FAVORABLE" if delta >= 0 else "ADVERSE",
                    "notes": "Paired aggregate M1-P minus M0-P net-benefit contrast; not a model-selection rule.",
                }
            ])
    frame = pd.DataFrame(rows)
    for family in FAMILY_PAIRS:
        mask = (frame["model_family"] == family) & frame["model_role"].eq(f"{family}_M1_minus_M0")
        deltas = pd.to_numeric(frame.loc[mask, "m1_minus_m0_net_benefit"], errors="coerce")
        ci_lower = pd.to_numeric(frame.loc[mask, "m1_minus_m0_ci_lower"], errors="coerce")
        if (deltas >= 0).mean() >= 0.60:
            descriptor = "M1_FAVORABLE_AT_MAJORITY_OF_RANGE"
        elif (deltas < 0).mean() >= 0.60:
            descriptor = "M1_ADVERSE_AT_MAJORITY_OF_RANGE"
        else:
            descriptor = "MIXED_NET_BENEFIT"
        stable_ci_fraction = float((ci_lower >= 0).mean()) if len(ci_lower) else np.nan
        frame.loc[mask, "stable_net_benefit_descriptor"] = descriptor
        frame.loc[mask, "nonnegative_delta_fraction"] = float((deltas >= 0).mean())
        frame.loc[mask, "ci_lower_nonnegative_fraction"] = stable_ci_fraction
    return frame


def selected_metadata(nested: dict, role: str) -> dict:
    item = nested[role]
    mode, unique_n = mode_parameter_summary(item["selected_rows"], item["family"])
    inner_failures = [float(x.get("inner_failures", np.nan)) for x in item["selected_rows"]]
    return {
        "outer_failures": item["outer_failures"],
        "inner_failure_total": int(np.nansum(inner_failures)) if inner_failures else 0,
        "selected_hyperparameter_mode": mode,
        "selected_hyperparameter_unique_N": unique_n,
        "stability": "STABLE" if item["stable"] else "UNSTABLE",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2C secondary binary analysis")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    (project_dir / "phase2c_intermediate").mkdir(parents=True, exist_ok=True)

    print("PHASE2C_STAGE=FROZEN_GUARD", flush=True)
    artifact_hashes = verify_frozen_artifacts(project_dir)
    phase2a_builder = load_module("phase2a_builder_for_phase2c_binary", project_dir / "78_PHASE2A_BUILD_ANALYTIC_DATA.py")
    phase2b_module = load_module("phase2b_loader_for_phase2c_binary", project_dir / "90_PHASE2B_EXTERNAL_VALIDATION.py")
    print("PHASE2C_STAGE=RECONSTRUCT_HRS_ELSA", flush=True)
    hrs = build_hrs_dataset(project_dir, raw_root, phase2a_builder)
    elsa = build_elsa_dataset(project_dir, raw_root, phase2b_module)

    splits = outer_splits(len(hrs["y"]))
    print("PHASE2C_STAGE=NESTED_HRS_BINARY", flush=True)
    nested = nested_internal(hrs["X"], hrs["decline_event"], splits)
    hrs_predictions = {role: item["oof"] for role, item in nested.items()}
    hrs_arrays = bootstrap_metric_arrays(hrs["decline_event"], hrs_predictions, np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(hrs["y"]), size=(BOOTSTRAP_B, len(hrs["y"]))))
    hrs_metadata = {role: selected_metadata(nested, role) for role in nested}
    hrs_metrics = metric_rows("HRS", "internal_nested_repeated_OOF", hrs["decline_event"], hrs_predictions, hrs_arrays, hrs_metadata, "internal")
    write_csv(project_dir / "92_BINARY_HRS_INTERNAL_VALIDATION.csv", hrs_metrics, args.overwrite)

    print("PHASE2C_STAGE=FIT_LOCKED_HRS_BINARY_AND_ELSA_PREDICT", flush=True)
    locked_models = fit_locked_hrs_models(hrs["X"], hrs["decline_event"])
    elsa_predictions = {
        role: predict_model(fitted, fitted["family"], fitted["layer"], elsa["X"])
        for role, fitted in locked_models.items()
    }
    elsa_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(elsa["y"]), size=(BOOTSTRAP_B, len(elsa["y"])))
    elsa_arrays = bootstrap_metric_arrays(elsa["decline_event"], elsa_predictions, elsa_indices)
    elsa_metrics = metric_rows("ELSA", "external_locked_HRS_fit", elsa["decline_event"], elsa_predictions, elsa_arrays, {}, "external")
    write_csv(project_dir / "93_BINARY_ELSA_EXTERNAL_VALIDATION.csv", elsa_metrics, args.overwrite)

    print("PHASE2C_STAGE=PAIRED_INCREMENT_AND_DCA", flush=True)
    hrs_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(hrs["y"]), size=(BOOTSTRAP_B, len(hrs["y"])))
    hrs_arrays_for_delta = bootstrap_metric_arrays(hrs["decline_event"], hrs_predictions, hrs_indices)
    increments = pd.concat(
        [
            increment_rows("HRS", "internal_nested_repeated_OOF", hrs["decline_event"], hrs_predictions, hrs_arrays_for_delta),
            increment_rows("ELSA", "external_locked_HRS_fit", elsa["decline_event"], elsa_predictions, elsa_arrays),
        ],
        ignore_index=True,
    )
    write_csv(project_dir / "94_BINARY_INCREMENTAL_COMPARISONS.csv", increments, args.overwrite)

    dca = pd.concat([dca_rows("HRS", hrs["decline_event"], hrs_predictions), dca_rows("ELSA", elsa["decline_event"], elsa_predictions)], ignore_index=True)
    write_csv(project_dir / "95_BINARY_DCA_SUMMARY.csv", dca, args.overwrite)

    print(
        "PHASE2C_BINARY_COMPLETE|"
        f"HRS_N={len(hrs['y'])}|HRS_EVENTS={int(hrs['decline_event'].sum())}|"
        f"ELSA_N={len(elsa['y'])}|ELSA_EVENTS={int(elsa['decline_event'].sum())}|"
        f"BOOTSTRAP_B={BOOTSTRAP_B}|BOOTSTRAP_SEED={BOOTSTRAP_SEED}|"
        f"ARTIFACT_HASHES={len(artifact_hashes)}|FINAL_STATUS=PHASE2C_BINARY_ENGINE_COMPLETE"
    )
    print(f"OUTPUTS={project_dir / '92_BINARY_HRS_INTERNAL_VALIDATION.csv'};{project_dir / '93_BINARY_ELSA_EXTERNAL_VALIDATION.csv'};{project_dir / '94_BINARY_INCREMENTAL_COMPARISONS.csv'};{project_dir / '95_BINARY_DCA_SUMMARY.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Phase2CBlocked as exc:
        print(f"{exc.status}|{exc.message}", file=sys.stderr)
        raise SystemExit(0)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
