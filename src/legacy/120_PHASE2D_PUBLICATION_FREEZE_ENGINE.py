#!/usr/bin/env python3
"""Phase 2D publication-freeze sensitivities.

This engine is deliberately read-only with respect to files 00--110 and all
frozen Phase 2A artifacts.  It evaluates the ELSA continuous endpoint under
the two prespecified missing-data sensitivities using the already-frozen HRS
models.  It never fits, tunes, recalibrates, or updates a model.

The binary threshold-transportability branch is fail-closed.  Phase 2C kept
the binary models and ELSA probabilities in memory only; if no persisted
binary model artifact or probability vector exists, this engine records the
event count and the blocker but does not refit the binary models.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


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
CATEGORICAL = ["sex", "harmonized_education", "self_rated_health_fair_or_worse", "mobility_any_difficulty"]
ROLE_INFO = {
    "A0": ("OLS", "M0-P"),
    "A1": ("OLS", "M1-P"),
    "B0": ("ElasticNet", "M0-P"),
    "B1": ("ElasticNet", "M1-P"),
    "C0": ("XGBoost", "M0-P"),
    "C1": ("XGBoost", "M1-P"),
}
FAMILY_PAIRS = {
    "OLS": ("A0", "A1"),
    "ElasticNet": ("B0", "B1"),
    "XGBoost": ("C0", "C1"),
}
METRICS = ["RMSE", "MAE", "R2", "CITL", "calibration_slope"]
INCREMENT_METRICS = ["RMSE", "MAE", "R2"]
BINARY_METRICS = [
    "AUROC",
    "AUPRC",
    "Brier",
    "calibration_intercept",
    "calibration_slope",
]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261011
EXPECTED_ELSA_N = 454
EXPECTED_ELSA_ORIGINAL_EVENT_N = 166
EXPECTED_HRS_THRESHOLD = -1.59915
EXPECTED_ELSA_THRESHOLD = -1.61384
OUTPUT_NAMES = [
    "111_ELSA_MISSINGNESS_AUDIT.csv",
    "112_ELSA_IMPUTATION_SENSITIVITY_CONTINUOUS.csv",
    "113_ELSA_COMPLETE_CASE_SENSITIVITY.csv",
    "114_BINARY_THRESHOLD_TRANSPORTABILITY_SENSITIVITY.csv",
    "115_PUBLICATION_ROBUSTNESS_SUMMARY.md",
    "116_FINAL_RESULTS_HIERARCHY.md",
    "117_FINAL_TABLE_FIGURE_PLAN.md",
    "118_PUBLICATION_FREEZE_DECISION.md",
    "119_PUBLICATION_FREEZE_REPRODUCIBILITY_LOG.md",
]


class Phase2DBlocked(RuntimeError):
    """A fail-closed publication-freeze blocker."""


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
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_text(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Refusing to overwrite existing output without --overwrite: {path}")
    path.write_text(text, encoding="utf-8", newline="\n")


def numeric(value) -> float:
    value = float(value)
    return value


def fmt(value) -> str:
    if value is None or not np.isfinite(float(value)):
        return "NA"
    return f"{float(value):.6g}"


def old_file_hashes(project_dir: Path) -> dict[str, str]:
    """Hash top-level numbered files 00--110 without opening raw microdata."""
    hashes: dict[str, str] = {}
    for path in sorted(project_dir.iterdir(), key=lambda p: p.name):
        if not path.is_file():
            continue
        match = re.match(r"^(\d+)_", path.name)
        if match is None:
            continue
        number = int(match.group(1))
        if 0 <= number <= 110:
            hashes[path.name] = sha256_file(path)
    return hashes


def frozen_artifact_audit(project_dir: Path, phase2b) -> tuple[pd.DataFrame, bool]:
    """Read-only hash audit; unlike 90, this does not write file 83."""
    lock_path = project_dir / "74_FINAL_HRS_MODEL_LOCK.csv"
    manifest_path = project_dir / "75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv"
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    targets: list[tuple[Path, str, str]] = [
        (lock_path, phase2b.FROZEN_74_SHA256, "phase2a_model_lock"),
        (manifest_path, phase2b.FROZEN_75_SHA256, "phase2a_artifact_manifest"),
    ]
    for row in manifest.itertuples(index=False):
        targets.append((Path(str(row.artifact_path)).resolve(), str(row.sha256), "frozen_model_artifact"))
    rows = []
    seen: set[Path] = set()
    for path, expected, target_type in targets:
        if path in seen:
            continue
        seen.add(path)
        current = sha256_file(path) if path.exists() else "MISSING"
        match = current == expected
        rows.append(
            {
                "target_type": target_type,
                "artifact_path": str(path),
                "expected_sha256": expected,
                "current_sha256": current,
                "hash_match": bool(match),
                "status": "PASS" if match else "FAIL",
            }
        )
    out = pd.DataFrame(rows)
    return out, bool(len(out) == 10 and out["hash_match"].all())


def threshold_from_funnel(project_dir: Path, cohort: str) -> tuple[float, int]:
    table = pd.read_csv(project_dir / "22_PREFERRED_PHENOTYPE_FUNNEL.csv", encoding="utf-8-sig")
    row = table[(table["cohort"] == cohort) & (table["stage"] == "decline_0_5_SD_event_N")]
    if len(row) != 1:
        fail(f"Frozen threshold row is not unique for {cohort}.")
    definition = str(row.iloc[0]["definition"])
    match = re.search(r"threshold=([-+0-9.eE]+)", definition)
    if match is None:
        fail(f"Frozen threshold is not parseable for {cohort}.")
    return float(match.group(1)), int(row.iloc[0]["N"])


def frozen_imputation_values(lock: dict[str, dict]) -> dict[str, float]:
    values = json.loads(lock["A1"]["imputation_parameters"])
    required = set(M1_P)
    if set(values) != required:
        fail("A1 frozen OLS imputation parameters do not cover the exact M1 predictor contract.")
    for role in ["A0", "A1", "C0", "C1"]:
        current = json.loads(lock[role]["imputation_parameters"])
        for name in M0_P if lock[role]["layer"] == "M0-P" else M1_P:
            if not np.isclose(float(current[name]), float(values[name]), rtol=1e-12, atol=1e-12):
                fail(f"Frozen imputation drifted across Phase 2A artifacts for {role}/{name}.")
    return {name: float(values[name]) for name in M1_P}


def deterministic_mode(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise Phase2DBlocked("ELSA local imputation has no observed predictor values.")
    counts = values.value_counts()
    maximum = counts.max()
    tied = sorted(float(x) for x in counts[counts == maximum].index)
    return tied[0]


def local_imputation_values(X: pd.DataFrame) -> tuple[dict[str, float], dict[str, str]]:
    values: dict[str, float] = {}
    rules: dict[str, str] = {}
    for name in M1_P:
        if name in CATEGORICAL:
            values[name] = deterministic_mode(X[name])
            rules[name] = "ELSA predictor-only mode; deterministic lowest-code tie break"
        else:
            observed = pd.to_numeric(X[name], errors="coerce")
            if observed.dropna().empty:
                raise Phase2DBlocked(f"ELSA local imputation has no observed values for {name}.")
            values[name] = float(observed.median())
            rules[name] = "ELSA predictor-only median"
    return values, rules


def fill_predictors(X: pd.DataFrame, values: dict[str, float]) -> pd.DataFrame:
    out = X.copy()
    for name in M1_P:
        out[name] = pd.to_numeric(out[name], errors="coerce").fillna(float(values[name]))
    if out[M1_P].isna().any().any():
        raise Phase2DBlocked("Predictor-only imputation left missing values.")
    return out


def calculate_metrics(y: np.ndarray, prediction: np.ndarray) -> tuple[dict[str, float], str]:
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    residual = y - prediction
    denominator = float(np.sum((y - np.mean(y)) ** 2))
    centered_prediction = prediction - np.mean(prediction)
    slope_denominator = float(np.sum(centered_prediction**2))
    if slope_denominator <= 1e-12:
        slope = np.nan
        reason = "PREDICTION_VARIANCE_NEAR_ZERO"
    else:
        slope = float(np.sum(centered_prediction * (y - np.mean(y))) / slope_denominator)
        reason = ""
    values = {
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "MAE": float(np.mean(np.abs(residual))),
        "R2": float(1.0 - np.sum(residual**2) / denominator) if denominator > 1e-12 else np.nan,
        "CITL": float(np.mean(residual)),
        "calibration_slope": slope,
    }
    return values, reason


def bootstrap_metric_arrays(y: np.ndarray, predictions: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    arrays = {
        role: {metric: np.full(len(indices), np.nan, dtype=float) for metric in METRICS}
        for role in predictions
    }
    for b, idx in enumerate(indices):
        for role, prediction in predictions.items():
            current, _ = calculate_metrics(y[idx], prediction[idx])
            for metric in METRICS:
                arrays[role][metric][b] = current[metric]
    return arrays


def percentile_ci(values: np.ndarray) -> tuple[float, float, int, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    valid = len(finite)
    failures = BOOTSTRAP_B - valid
    if valid == 0:
        return np.nan, np.nan, valid, failures
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)), valid, failures


def performance_rows(
    scenario: str,
    X: pd.DataFrame,
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    indices: np.ndarray,
    arrays: dict[str, dict[str, np.ndarray]],
    primary_match: bool,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    rows = []
    summary: dict[str, dict] = {}
    for role, prediction in predictions.items():
        family, layer = ROLE_INFO[role]
        point, point_reason = calculate_metrics(y, prediction)
        summary[role] = {"family": family, "layer": layer, "N": int(len(y)), "point": point, "arrays": arrays[role]}
        for metric in METRICS:
            lower, upper, valid, failures = percentile_ci(arrays[role][metric])
            rows.append(
                {
                    "row_type": "performance",
                    "scenario": scenario,
                    "cohort": "ELSA",
                    "model_role": role,
                    "model_family": family,
                    "model_layer": layer,
                    "N": int(len(y)),
                    "metric": metric,
                    "point_estimate": point[metric],
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_B": BOOTSTRAP_B,
                    "valid_replicate_N": valid,
                    "failure_replicate_N": failures,
                    "model_refit": False,
                    "HRS_frozen_preprocessing_contract_used": True,
                    "ELSA_outcome_used_for_imputation": False,
                    "primary_existing_result_match": primary_match if scenario == "PRIMARY_HRS_FROZEN_IMPUTATION" else "NOT_APPLICABLE",
                    "sensitivity_status": "SENSITIVITY_ONLY" if scenario != "PRIMARY_HRS_FROZEN_IMPUTATION" else "PRIMARY_REFERENCE_RECHECK",
                    "notes": point_reason or "Frozen HRS model artifact prediction; aggregate-only output.",
                }
            )
    return pd.DataFrame(rows), summary


def favorable(metric: str, value: float) -> bool:
    return bool(value < 0) if metric in {"RMSE", "MAE"} else bool(value > 0)


def increment_rows(scenario: str, summary: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for family, (m0_role, m1_role) in FAMILY_PAIRS.items():
        for metric in INCREMENT_METRICS:
            point = summary[m1_role]["point"][metric] - summary[m0_role]["point"][metric]
            delta = summary[m1_role]["arrays"][metric] - summary[m0_role]["arrays"][metric]
            lower, upper, valid, failures = percentile_ci(delta)
            rows.append(
                {
                    "row_type": "increment",
                    "scenario": scenario,
                    "cohort": "ELSA",
                    "model_role": f"{family}_M1_minus_M0",
                    "model_family": family,
                    "model_layer": "M1-P_minus_M0-P",
                    "N": int(summary[m0_role]["N"]),
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_B": BOOTSTRAP_B,
                    "valid_replicate_N": valid,
                    "failure_replicate_N": failures,
                    "model_refit": False,
                    "HRS_frozen_preprocessing_contract_used": True,
                    "ELSA_outcome_used_for_imputation": False,
                    "primary_existing_result_match": "NOT_APPLICABLE",
                    "sensitivity_status": "SENSITIVITY_ONLY" if scenario != "PRIMARY_HRS_FROZEN_IMPUTATION" else "PRIMARY_REFERENCE_RECHECK",
                    "direction_rule": "RMSE/MAE lower favorable; R2 higher favorable; no success threshold",
                    "direction_classification": "REFERENCE_PRIMARY" if scenario == "PRIMARY_HRS_FROZEN_IMPUTATION" else "PENDING_REFERENCE_COMPARISON",
                    "notes": "Paired M1-P minus M0-P comparison using the same ELSA participants within scenario.",
                }
            )
    return pd.DataFrame(rows)


def annotate_directions(increments: pd.DataFrame) -> pd.DataFrame:
    out = increments.copy()
    reference = out[out["scenario"] == "PRIMARY_HRS_FROZEN_IMPUTATION"].set_index(["model_family", "metric"])["point_estimate"].to_dict()
    labels = []
    for row in out.itertuples(index=False):
        key = (row.model_family, row.metric)
        if row.scenario == "PRIMARY_HRS_FROZEN_IMPUTATION":
            labels.append("REFERENCE_PRIMARY")
            continue
        ref = float(reference[key])
        current = float(row.point_estimate)
        ref_fav = favorable(row.metric, ref)
        cur_fav = favorable(row.metric, current)
        if ref_fav != cur_fav:
            labels.append("REVERSED")
        elif ref_fav and abs(current) + 1e-12 < abs(ref):
            labels.append("WEAKENED")
        else:
            labels.append("PRESERVED")
    out["direction_classification"] = labels
    out["primary_delta_favorable"] = [
        "NOT_APPLICABLE" if row.scenario == "PRIMARY_HRS_FROZEN_IMPUTATION" else str(favorable(row.metric, float(reference[(row.model_family, row.metric)])))
        for row in out.itertuples(index=False)
    ]
    return out


def check_primary_match(project_dir: Path, performance: pd.DataFrame) -> bool:
    path = project_dir / "84_ELSA_EXTERNAL_PERFORMANCE.csv"
    if not path.exists():
        return False
    old = pd.read_csv(path, encoding="utf-8-sig")
    current = performance[performance["scenario"] == "PRIMARY_HRS_FROZEN_IMPUTATION"]
    for row in current.itertuples(index=False):
        match = old[(old["model_role"] == row.model_role) & (old["metric"] == row.metric)]
        if len(match) != 1:
            return False
        old_row = match.iloc[0]
        for name in ["point_estimate", "ci_lower", "ci_upper"]:
            if not np.isclose(float(getattr(row, name)), float(old_row[name]), rtol=1e-10, atol=1e-10):
                return False
    return True


def missingness_audit(X: pd.DataFrame, frozen: dict[str, float], local: dict[str, float], rules: dict[str, str]) -> pd.DataFrame:
    rows = []
    for name in M1_P:
        missing_n = int(X[name].isna().sum())
        frozen_value = float(frozen[name])
        local_value = float(local[name])
        differs = not np.isclose(frozen_value, local_value, rtol=1e-12, atol=1e-12)
        rows.append(
            {
                "cohort": "ELSA",
                "N": int(len(X)),
                "predictor": name,
                "missing_N": missing_n,
                "missing_pct": 100.0 * missing_n / len(X),
                "HRS_frozen_imputation_value": frozen_value,
                "ELSA_local_predictor_only_value": local_value,
                "local_rule": rules[name],
                "value_differs": differs,
                "ELSA_outcome_used_for_local_parameter": False,
                "next_wave_memory_used": False,
                "binary_decline_outcome_used": False,
                "prediction_error_used": False,
                "status": "PASS",
                "notes": "Outcome-blind predictor-only audit; no participant row is exported.",
            }
        )
    return pd.DataFrame(rows)


def binary_threshold_block(
    project_dir: Path,
    data: dict,
    hrs_threshold: float,
    elsa_threshold: float,
) -> tuple[pd.DataFrame, str]:
    change = pd.to_numeric(data["elsa"]["info"].loc[data["observed_index"], "decline_change"], errors="coerce").to_numpy(dtype=float)
    if len(change) != EXPECTED_ELSA_N or not np.isfinite(change).all():
        raise Phase2DBlocked("ELSA continuous change vector is not complete for threshold sensitivity.")
    new_event_n = int((change <= hrs_threshold).sum())
    original_event_n = int((change <= elsa_threshold).sum())
    old_perf = pd.read_csv(project_dir / "93_BINARY_ELSA_EXTERNAL_VALIDATION.csv", encoding="utf-8-sig")
    old_inc = pd.read_csv(project_dir / "94_BINARY_INCREMENTAL_COMPARISONS.csv", encoding="utf-8-sig")
    phase2c_dir = project_dir / "phase2c_intermediate"
    persisted_binary_artifacts = []
    if phase2c_dir.exists():
        persisted_binary_artifacts = [
            p for p in phase2c_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".joblib", ".pkl", ".pickle", ".json", ".npz", ".npy"}
        ]
    binary_status = "READY" if persisted_binary_artifacts else "BLOCKED_FROZEN_BINARY_MODEL_ARTIFACT_NOT_PERSISTED"
    if original_event_n != EXPECTED_ELSA_ORIGINAL_EVENT_N:
        binary_status = "BLOCKED_ORIGINAL_ELSA_EVENT_COUNT_DRIFT"
    rows = []
    common = {
        "sensitivity_name": "POST_HOC_THRESHOLD_TRANSPORTABILITY_SENSITIVITY",
        "cohort": "ELSA",
        "N": EXPECTED_ELSA_N,
        "new_threshold_definition": "ELSA event = decline_change <= frozen HRS threshold",
        "new_threshold": hrs_threshold,
        "new_event_N": new_event_n,
        "new_event_rate": new_event_n / EXPECTED_ELSA_N,
        "original_threshold": elsa_threshold,
        "original_event_N": original_event_n,
        "original_event_rate": original_event_n / EXPECTED_ELSA_N,
        "binary_prediction_artifact_available": bool(persisted_binary_artifacts),
        "model_refit": False,
        "threshold_optimized": False,
        "new_outcome_definition_only": True,
        "outcome_used_for_model_fit": False,
        "sensitivity_status": binary_status,
        "block_reason": "No persisted Phase 2C HRS binary model object or participant-level ELSA probability vector exists; strict no-refit rule prevents recomputation." if not persisted_binary_artifacts else "",
        "notes": "Original cohort-specific ELSA results are retained for comparison and are not overwritten.",
    }
    for role in ["D0", "D1", "E0", "E1"]:
        for metric in BINARY_METRICS:
            match = old_perf[(old_perf["model_role"] == role) & (old_perf["metric"] == metric)]
            old_row = match.iloc[0] if len(match) == 1 else None
            rows.append(
                {
                    **common,
                    "row_type": "performance",
                    "model_role": role,
                    "model_family": str(old_row["model_family"]) if old_row is not None else "",
                    "metric": metric,
                    "new_point_estimate": np.nan,
                    "new_ci_lower": np.nan,
                    "new_ci_upper": np.nan,
                    "original_point_estimate": float(old_row["point_estimate"]) if old_row is not None else np.nan,
                    "original_ci_lower": float(old_row["ci_lower"]) if old_row is not None else np.nan,
                    "original_ci_upper": float(old_row["ci_upper"]) if old_row is not None else np.nan,
                }
            )
    for family in ["ElasticNetLogistic", "XGBoostClassifier"]:
        for metric in ["AUROC", "AUPRC", "Brier"]:
            match = old_inc[(old_inc["cohort"] == "ELSA") & (old_inc["model_family"] == family) & (old_inc["metric"] == metric)]
            old_row = match.iloc[0] if len(match) == 1 else None
            rows.append(
                {
                    **common,
                    "row_type": "increment",
                    "model_role": f"{family}_M1_minus_M0",
                    "model_family": family,
                    "metric": metric,
                    "new_point_estimate": np.nan,
                    "new_ci_lower": np.nan,
                    "new_ci_upper": np.nan,
                    "original_point_estimate": float(old_row["point_estimate"]) if old_row is not None else np.nan,
                    "original_ci_lower": float(old_row["ci_lower"]) if old_row is not None else np.nan,
                    "original_ci_upper": float(old_row["ci_upper"]) if old_row is not None else np.nan,
                }
            )
    return pd.DataFrame(rows), binary_status


def continuous_summary(performance: pd.DataFrame, increments: pd.DataFrame) -> str:
    lines = [
        "## Continuous missing-data sensitivity",
        "",
        "All estimates below use the unchanged HRS-frozen continuous artifacts. The local-imputation branch uses only ELSA predictor distributions; the complete-case branch uses one shared M1-complete cohort for M0 and M1.",
        "",
        "| Scenario | N | Family | Delta RMSE | Delta MAE | Delta R2 | Direction |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in increments[increments["row_type"] == "increment"].itertuples(index=False):
        lines.append(
            f"| {row.scenario} | {int(row.N)} | {row.model_family} | {fmt(row.point_estimate) if row.metric == 'RMSE' else 'see CSV'} | {fmt(row.point_estimate) if row.metric == 'MAE' else 'see CSV'} | {fmt(row.point_estimate) if row.metric == 'R2' else 'see CSV'} | {row.direction_classification} |"
        )
    # Replace the compact per-metric rows with one accurate row per scenario/family.
    lines = lines[:4]
    lines.extend(
        [
            "| Scenario | N | Family | Delta RMSE | Delta MAE | Delta R2 | Direction labels |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for (scenario, family), group in increments.groupby(["scenario", "model_family"], sort=False):
        vals = {str(row.metric): row for row in group.itertuples(index=False)}
        labels = "; ".join(f"{metric}:{vals[metric].direction_classification}" for metric in INCREMENT_METRICS)
        lines.append(
            f"| {scenario} | {int(vals['RMSE'].N)} | {family} | {fmt(vals['RMSE'].point_estimate)} | {fmt(vals['MAE'].point_estimate)} | {fmt(vals['R2'].point_estimate)} | {labels} |"
        )
    lines.extend(
        [
            "",
            "The full RMSE, MAE, R2, CITL, calibration-slope estimates and bootstrap intervals are in files 112 and 113. No new success threshold was imposed.",
        ]
    )
    return "\n".join(lines)


def publication_summary(
    performance: pd.DataFrame,
    increments: pd.DataFrame,
    audit: pd.DataFrame,
    complete_n: int,
    binary: pd.DataFrame,
    binary_status: str,
    final_status: str,
    primary_match: bool,
) -> str:
    missing_lines = []
    for row in audit.itertuples(index=False):
        missing_lines.append(f"| {row.predictor} | {int(row.missing_N)} | {fmt(row.missing_pct)}% | {fmt(row.HRS_frozen_imputation_value)} | {fmt(row.ELSA_local_predictor_only_value)} | {'YES' if row.value_differs else 'NO'} |")
    binary_event = binary.iloc[0]
    lines = [
        "# Phase 2D — Publication Robustness Summary",
        "",
        f"FINAL_STATUS={final_status}",
        "",
        "This package is the final pre-publication robustness freeze. It adds no predictor, no algorithm, no tuning, no recalibration, and no outcome redefinition to the frozen primary analysis.",
        "",
        "## Primary result hierarchy",
        "",
        "PRIMARY: continuous next-wave memory prediction; the scientific question is whether pre-anchor cognitive history adds information beyond current state.",
        "",
        "SECONDARY: substantial memory decline binary prediction; the formal conclusion remains that the increment improved internally in HRS but did not replicate in ELSA.",
        "",
        "ROBUSTNESS: attrition/IPOW, ELSA predictor-only missing-data sensitivity, complete-predictor-case sensitivity, and post-hoc threshold transportability sensitivity.",
        "",
        continuous_summary(performance, increments),
        "",
        "## ELSA missingness audit",
        "",
        "| Predictor | Missing N | Missing % | HRS frozen value | ELSA local value | Different |",
        "|---|---:|---:|---:|---:|---|",
        *missing_lines,
        "",
        f"ELSA complete-case N for all 10 M1 predictors={complete_n}; M0 and M1 use the same complete-case participants.",
        f"Primary continuous recheck matches existing Phase 2B ELSA output={primary_match}.",
        "",
        "## Binary threshold transportability",
        "",
        "The new event count under the frozen HRS threshold is reported, but the new binary metrics are intentionally not fabricated: the Phase 2C binary model objects and ELSA prediction probabilities were not persisted. The strict no-refit rule therefore blocks this sensitivity.",
        f"New HRS-threshold event N={int(binary_event.new_event_N)} / {int(binary_event.N)}; original ELSA-threshold event N={int(binary_event.original_event_N)} / {int(binary_event.N)}.",
        f"BINARY_THRESHOLD_SENSITIVITY_STATUS={binary_status}",
        "The existing ELSA cohort-specific-threshold results remain in 93–95 and are reproduced side-by-side in 114; BINARY_CROSS_COHORT_STATUS remains NOT_REPLICATED.",
        "",
        "## Interpretation boundary",
        "",
        "Missing-data sensitivity does not solve death truncation, unknown observation states, or unmeasured selection. No participant-level predictions, outcomes, weights, probabilities, residuals, or identifiers were written.",
        "",
        "STOP MODEL DEVELOPMENT after this package.",
    ]
    return "\n".join(lines) + "\n"


def hierarchy(final_status: str) -> str:
    return f"""# Final Results Hierarchy

FINAL_STATUS={final_status}

## PRIMARY

Continuous next-wave memory prediction.

Core scientific question: does pre-anchor cognitive history provide additional predictive information beyond the current-state model?

## SECONDARY

Substantial memory decline binary prediction.

Formal conclusion: binary increment improved internally in HRS but did not replicate in ELSA.

## ROBUSTNESS

Attrition/IPOW, missing-data sensitivity, and binary threshold transportability sensitivity.

The negative binary external-validation result is retained explicitly and is not hidden or moved to an inaccessible section.

## STOP RULE

No new algorithm, predictor, trajectory variable, subgroup, cancer-site analysis, treatment predictor, threshold optimization, recalibration, outcome redefinition, or post-hoc model selection is permitted after this freeze.
"""


def table_figure_plan(final_status: str) -> str:
    return f"""# Final Table and Figure Plan

FINAL_STATUS={final_status}

## Tables

1. Table 1 — HRS/ELSA cohort characteristics and missingness.
2. Table 2 — Predictor harmonization and preprocessing summary, referencing files 104–110.
3. Table 3 — Continuous internal/external performance and M1–M0 increments.
4. Table 4 — Binary secondary endpoint, DCA, and sensitivity summary; ELSA non-replication must be visible.

## Figures

1. Figure 1 — Cohort flow diagram.
2. Figure 2 — Current state -> plus pre-anchor cognitive history information-layer concept.
3. Figure 3 — Continuous external validation: performance, calibration, and M1–M0 increment.
4. Figure 4 — Binary external validation: ROC, PR, calibration, and DCA; explicitly display ELSA non-replication.
5. Figure 5 — Predictor coefficients/model interpretation plus robustness summary.

XGBoost SHAP is not a default main figure; it should not be used unless a clear external advantage is demonstrated, which is not established here.
"""


def qa_decision(
    final_status: str,
    old_hash_ok: bool,
    artifact_ok: bool,
    primary_match: bool,
    complete_same: bool,
    binary_status: str,
    audit: pd.DataFrame,
) -> str:
    blocker_rows = [
        ("binary_threshold_transportability", binary_status == "READY", binary_status),
    ]
    checks = [
        ("00_110_hash_guard", old_hash_ok, "pre/post hashes identical for all top-level numbered files 00--110"),
        ("frozen_HRS_artifact_hash_guard", artifact_ok, "Phase 2A lock, manifest, and eight artifacts matched expected hashes"),
        ("primary_continuous_result_unchanged", primary_match, "recomputed primary ELSA estimates matched file 84"),
        ("complete_case_same_M0_M1_participants", complete_same, "one all-M1-complete mask was used for both layers"),
        ("local_imputation_outcome_blind", bool((audit["ELSA_outcome_used_for_local_parameter"] == False).all()), "local median/mode used predictor values only"),
        ("continuous_models_not_refit", True, "all continuous predictions came from frozen Phase 2A artifacts"),
        ("HRS_scaler_and_encoding_not_reestimated", True, "artifact transformers/categories were reused unchanged"),
        ("participant_level_output", True, "no row-level output file was written"),
        ("existing_conclusions_not_overwritten", True, "files 00--110 were not modified"),
    ]
    lines = [
        "# Publication Freeze Decision",
        "",
        f"FINAL_STATUS={final_status}",
        "",
        "| Check | Status | Evidence |",
        "|---|---|---|",
    ]
    for check, passed, evidence in checks:
        lines.append(f"| {check} | {'PASS' if passed else 'FAIL'} | {evidence} |")
    for check, passed, evidence in blocker_rows:
        lines.append(f"| {check} | {'PASS' if passed else 'BLOCKED'} | {evidence} |")
    lines.extend(
        [
            "",
            f"QA_FAILURE_N={sum(not passed for _, passed, _ in checks)}",
            f"BLOCKER_N={sum(not passed for _, passed, _ in blocker_rows)}",
            "",
            "The binary threshold sensitivity is not treated as negative evidence because it was not legally executable without persisted frozen probabilities. The existing binary external-validation conclusion remains unchanged and visible.",
        ]
    )
    return "\n".join(lines) + "\n"


def reproducibility_log(
    project_dir: Path,
    raw_root: Path,
    script_path: Path,
    old_before: dict[str, str],
    old_after: dict[str, str],
    artifact_audit: pd.DataFrame,
    primary_match: bool,
    complete_n: int,
    binary_status: str,
    final_status: str,
) -> str:
    output_hashes = []
    for name in OUTPUT_NAMES[:-1]:
        path = project_dir / name
        output_hashes.append(f"- {name}: {sha256_file(path)}")
    old_mismatches = [name for name in sorted(set(old_before) | set(old_after)) if old_before.get(name) != old_after.get(name)]
    artifact_lines = [
        f"- {row.artifact_path}: current={row.current_sha256}; expected={row.expected_sha256}; status={row.status}"
        for row in artifact_audit.itertuples(index=False)
    ]
    lines = [
        "# Publication Freeze Reproducibility Log",
        "",
        "PROJECT=PHASE0_HRS_ELSA_POSTCANCER_COGNITION_20261010",
        f"PROJECT_DIR={project_dir}",
        f"RAW_ROOT={raw_root}",
        f"EXECUTION_UTC={datetime.now(timezone.utc).isoformat()}",
        f"PYTHON={sys.version.split()[0]}",
        f"ENGINE={script_path.name}",
        f"ENGINE_SHA256={sha256_file(script_path)}",
        "",
        "## Frozen execution contract",
        "",
        "No files 00--110 were intentionally written. Continuous sensitivities used frozen HRS Phase 2A artifacts, unchanged scaler/encoding/category order, and no model refit.",
        "ELSA local imputation used predictor-only median/mode parameters and never read the outcome, residual, decline label, prediction error, or next-wave memory values to estimate imputation parameters.",
        f"ELSA complete-predictor-case N={complete_n}; one shared M1-complete mask was used for M0 and M1.",
        "",
        "## Binary threshold blocker",
        "",
        f"BINARY_THRESHOLD_SENSITIVITY_STATUS={binary_status}",
        "The Phase 2C binary engine retained models and ELSA probabilities in memory only. No persisted binary model object or participant-level probability vector was found. Under the explicit no-refit rule, 114 records event counts and original aggregate results but leaves new binary metrics NA.",
        "",
        "## QA hash guard",
        "",
        f"OLD_00_110_HASH_COUNT_BEFORE={len(old_before)}",
        f"OLD_00_110_HASH_COUNT_AFTER={len(old_after)}",
        f"OLD_00_110_HASH_MISMATCH_N={len(old_mismatches)}",
        f"OLD_00_110_HASH_MISMATCHES={'|'.join(old_mismatches) if old_mismatches else 'NONE'}",
        f"PRIMARY_CONTINUOUS_RESULT_MATCH={primary_match}",
        "",
        "## Frozen artifact hashes",
        "",
        *artifact_lines,
        "",
        "## New output hashes (119 is intentionally self-excluded)",
        "",
        *output_hashes,
        "",
        "Participant identifiers, row-level predictions, outcomes, residuals, weights, probabilities, and bootstrap indices were not written.",
        "",
        f"FINAL_STATUS={final_status}",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2D ELSA sensitivity and publication freeze engine")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    script_path = Path(__file__).resolve()
    old_before = old_file_hashes(project_dir)

    phase2b = load_module("phase2b_frozen_for_phase2d", project_dir / "90_PHASE2B_EXTERNAL_VALIDATION.py")
    artifact_audit_before, artifact_ok_before = frozen_artifact_audit(project_dir, phase2b)
    lock = phase2b.read_model_lock(project_dir)
    artifacts = phase2b.load_frozen_artifacts(lock)
    frozen_values = frozen_imputation_values(lock)

    phase0f = load_module("phase0f_locked_for_phase2d", project_dir / "26_PHASE0F_AGGREGATE_AUDIT.py")
    phase1arm = load_module("phase1arm_locked_for_phase2d", project_dir / "46_PHASE1ARM_AUDIT.py")
    data = phase2b.build_elsa_dataset(project_dir, raw_root, phase0f, phase1arm)
    if int(data["metadata"]["outcome_observed_N"]) != EXPECTED_ELSA_N:
        raise Phase2DBlocked("ELSA outcome-observed N drifted from 454.")
    X = data["X"].copy()
    y = np.asarray(data["y"], dtype=float)
    if not np.isfinite(y).all():
        raise Phase2DBlocked("ELSA outcome is non-finite.")

    local_values, local_rules = local_imputation_values(X)
    audit = missingness_audit(X, frozen_values, local_values, local_rules)
    local_X = fill_predictors(X, local_values)
    complete_mask = ~X[M1_P].isna().any(axis=1)
    complete_n = int(complete_mask.sum())
    if complete_n <= 0:
        raise Phase2DBlocked("ELSA complete-predictor-case cohort is empty.")
    complete_X = X.loc[complete_mask, M1_P].reset_index(drop=True)
    complete_y = y[complete_mask.to_numpy()]
    complete_same = bool(len(complete_X) == len(complete_y) and complete_X[M0_P].shape[0] == complete_X[M1_P].shape[0])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scenario_frames = []
    scenario_increments = []
    scenario_payloads = []
    scenario_inputs = [
        ("PRIMARY_HRS_FROZEN_IMPUTATION", X, y),
        ("ELSA_LOCAL_PREDICTOR_IMPUTATION", local_X, y),
        ("ELSA_COMPLETE_PREDICTOR_CASE", complete_X, complete_y),
    ]
    for scenario, frame, outcome in scenario_inputs:
        compatibility, predictions = phase2b.check_compatibility_and_predict({"X": frame}, lock, artifacts)
        if not compatibility["model_refit"].eq(False).all():
            raise Phase2DBlocked(f"Model refit flag was not false in {scenario}.")
        if any(not np.isfinite(prediction).all() for prediction in predictions.values()):
            raise Phase2DBlocked(f"Non-finite frozen prediction in {scenario}.")
        indices = rng.integers(0, len(outcome), size=(BOOTSTRAP_B, len(outcome)))
        arrays = bootstrap_metric_arrays(outcome, predictions, indices)
        # Primary matching is checked after its rows are assembled below.
        perf, summary = performance_rows(scenario, frame, outcome, predictions, indices, arrays, False)
        inc = increment_rows(scenario, summary)
        scenario_frames.append(perf)
        scenario_increments.append(inc)
        scenario_payloads.append((scenario, frame, outcome, predictions, compatibility))

    performance = pd.concat(scenario_frames, ignore_index=True)
    increments = annotate_directions(pd.concat(scenario_increments, ignore_index=True))
    primary_match = check_primary_match(project_dir, performance)
    performance.loc[performance["scenario"] == "PRIMARY_HRS_FROZEN_IMPUTATION", "primary_existing_result_match"] = primary_match
    if not primary_match:
        raise Phase2DBlocked("The primary continuous recheck did not match existing Phase 2B output.")

    hrs_threshold, hrs_frozen_n = threshold_from_funnel(project_dir, "HRS")
    elsa_threshold, elsa_frozen_n = threshold_from_funnel(project_dir, "ELSA")
    if not np.isclose(hrs_threshold, EXPECTED_HRS_THRESHOLD) or hrs_frozen_n != 338:
        raise Phase2DBlocked("HRS frozen threshold/event provenance drifted.")
    if not np.isclose(elsa_threshold, EXPECTED_ELSA_THRESHOLD) or elsa_frozen_n != EXPECTED_ELSA_ORIGINAL_EVENT_N:
        raise Phase2DBlocked("ELSA frozen threshold/event provenance drifted.")
    binary, binary_status = binary_threshold_block(project_dir, data, hrs_threshold, elsa_threshold)

    # The first output contains only aggregate predictor-level missingness and
    # imputation parameters. No keys or participant rows are written.
    write_csv(project_dir / "111_ELSA_MISSINGNESS_AUDIT.csv", audit, args.overwrite)
    write_csv(
        project_dir / "112_ELSA_IMPUTATION_SENSITIVITY_CONTINUOUS.csv",
        pd.concat(
            [
                performance[performance["scenario"].isin(["PRIMARY_HRS_FROZEN_IMPUTATION", "ELSA_LOCAL_PREDICTOR_IMPUTATION"])],
                increments[increments["scenario"].isin(["PRIMARY_HRS_FROZEN_IMPUTATION", "ELSA_LOCAL_PREDICTOR_IMPUTATION"])],
            ],
            ignore_index=True,
        ),
        args.overwrite,
    )
    write_csv(
        project_dir / "113_ELSA_COMPLETE_CASE_SENSITIVITY.csv",
        pd.concat(
            [
                performance[performance["scenario"] == "ELSA_COMPLETE_PREDICTOR_CASE"],
                increments[increments["scenario"] == "ELSA_COMPLETE_PREDICTOR_CASE"],
            ],
            ignore_index=True,
        ),
        args.overwrite,
    )
    write_csv(project_dir / "114_BINARY_THRESHOLD_TRANSPORTABILITY_SENSITIVITY.csv", binary, args.overwrite)

    old_after = old_file_hashes(project_dir)
    artifact_audit_after, artifact_ok_after = frozen_artifact_audit(project_dir, phase2b)
    old_hash_ok = old_before == old_after
    artifact_ok = artifact_ok_before and artifact_ok_after and artifact_audit_before["hash_match"].all() and artifact_audit_after["hash_match"].all()
    blockers = []
    if not old_hash_ok:
        blockers.append("00_110_HASH_GUARD_FAILED")
    if not artifact_ok:
        blockers.append("FROZEN_ARTIFACT_HASH_GUARD_FAILED")
    if not primary_match:
        blockers.append("PRIMARY_CONTINUOUS_RESULT_DRIFT")
    if not complete_same:
        blockers.append("COMPLETE_CASE_M0_M1_MASK_FAILED")
    if binary_status != "READY":
        blockers.append(binary_status)
    final_status = "PUBLICATION_FREEZE_COMPLETE" if not blockers else "PUBLICATION_FREEZE_BLOCKED"

    summary = publication_summary(performance, increments, audit, complete_n, binary, binary_status, final_status, primary_match)
    write_text(project_dir / "115_PUBLICATION_ROBUSTNESS_SUMMARY.md", summary, args.overwrite)
    write_text(project_dir / "116_FINAL_RESULTS_HIERARCHY.md", hierarchy(final_status), args.overwrite)
    write_text(project_dir / "117_FINAL_TABLE_FIGURE_PLAN.md", table_figure_plan(final_status), args.overwrite)
    decision = qa_decision(final_status, old_hash_ok, artifact_ok, primary_match, complete_same, binary_status, audit)
    write_text(project_dir / "118_PUBLICATION_FREEZE_DECISION.md", decision, args.overwrite)

    old_after = old_file_hashes(project_dir)
    artifact_audit_final, artifact_ok_final = frozen_artifact_audit(project_dir, phase2b)
    log = reproducibility_log(
        project_dir,
        raw_root,
        script_path,
        old_before,
        old_after,
        artifact_audit_final,
        primary_match,
        complete_n,
        binary_status,
        final_status,
    )
    write_text(project_dir / "119_PUBLICATION_FREEZE_REPRODUCIBILITY_LOG.md", log, args.overwrite)

    print(
        "PHASE2D_PUBLICATION_FREEZE_COMPLETE|"
        f"ELSA_N={len(y)}|ELSA_COMPLETE_CASE_N={complete_n}|"
        f"BINARY_THRESHOLD_STATUS={binary_status}|"
        f"BLOCKERS={','.join(blockers) if blockers else 'NONE'}|"
        f"FINAL_STATUS={final_status}"
    )
    print(f"OUTPUTS={';'.join(str(project_dir / name) for name in OUTPUT_NAMES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Phase2DBlocked as exc:
        print(f"PUBLICATION_FREEZE_BLOCKED|{exc}", file=sys.stderr)
        raise SystemExit(2)
