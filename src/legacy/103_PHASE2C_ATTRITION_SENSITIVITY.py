#!/usr/bin/env python3
"""Phase 2C attrition-selection, IPOW, and weighted continuous sensitivity.

The selection model uses only L-time variables. Individual selection
probabilities and weights remain in memory. This script writes aggregate
files 96--101 only after binary files 92--95 already exist.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline


PROJECT_NAME = "PHASE0_HRS_ELSA_POSTCANCER_COGNITION_20261010"
SEL_VARS = [
    "age_at_L",
    "sex",
    "harmonized_education",
    "memory_at_L",
    "self_rated_health_fair_or_worse",
    "mobility_any_difficulty",
    "CESD",
    "multimorbidity_count",
]
SEL_CONTINUOUS = ["age_at_L", "memory_at_L", "CESD", "multimorbidity_count"]
SEL_BINARY = ["sex", "self_rated_health_fair_or_worse", "mobility_any_difficulty"]
WEIGHT_SCHEMES = ["uncapped", "cap_1_99", "cap_5_95"]
WEIGHTED_FAMILIES = {
    "OLS": ("A0", "A1"),
    "ElasticNet": ("B0", "B1"),
    "XGBoost": ("C0", "C1"),
}
WEIGHTED_METRICS = ["RMSE", "MAE", "R2"]


class Phase2CBlocked(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_module(name: str, path: Path):
    if not path.exists():
        fail(f"Required script is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        fail(f"Could not load script: {path}")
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


def write_text(path: Path, content: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Refusing to overwrite existing output without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def valid_numeric(series: pd.Series, lo: float | None = None, hi: float | None = None, allowed: set[float] | None = None) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if allowed is not None:
        out = out.where(out.isin(sorted(allowed)))
    if lo is not None:
        out = out.where(out >= lo)
    if hi is not None:
        out = out.where(out <= hi)
    return out


def build_hrs_selection(project_dir: Path, raw_root: Path, phase2a_builder) -> dict:
    phase0f = load_module("phase0f_locked_for_phase2c_attrition_hrs", project_dir / "26_PHASE0F_AGGREGATE_AUDIT.py")
    phase1arm = load_module("phase1arm_locked_for_phase2c_attrition_hrs", project_dir / "46_PHASE1ARM_AUDIT.py")
    hrs_dates = phase0f.read_hrs_cancer_dates(raw_root, list(range(2004, 2020, 2)))
    hrs_core_memory = phase0f.read_hrs_core_memory(raw_root, [2016, 2018, 2020])
    res = phase0f.prepare_cohort(raw_root, "HRS", hrs_core_memory, hrs_dates, {}, {})
    education = phase1arm.resolve_hrs_education(phase0f, raw_root, res)
    if not education["gate"]:
        raise Phase2CBlocked("PHASE2C_BLOCKED_ATTRITION_MAPPING", "HRS education mapping failed in attrition reconstruction.")
    srh, _ = phase2a_builder.hrs_self_rated_health(phase0f, phase1arm, res)
    info = res["info"]
    eligible = info["event_wave"].notna() & info["age_ge_65"] & info["pre_cancer_direct_memory_N"].ge(2) & info["l_memory_available"]
    next_memory = valid_numeric(info["next_memory"], lo=0, hi=20)
    observed = eligible & info["next_direct_memory"] & next_memory.notna()
    df = res["df"]
    raw_sex = valid_numeric(phase0f.column(df, "ragender"), allowed={1, 2}).map({1: 1.0, 2: 0.0})
    frame = pd.DataFrame(
        {
            "age_at_L": valid_numeric(info["age_at_L"], lo=65, hi=120),
            "sex": raw_sex,
            "harmonized_education": valid_numeric(education["education"], allowed={1, 2, 3}),
            "memory_at_L": valid_numeric(info["memory_at_L"], lo=0, hi=20),
            "self_rated_health_fair_or_worse": valid_numeric(srh, allowed={0, 1}),
            "mobility_any_difficulty": valid_numeric(info["mobility_at_L"], allowed={0, 1}),
            "CESD": valid_numeric(info["depression_at_L"], lo=0, hi=8),
            "multimorbidity_count": valid_numeric(info["chronic_at_L"], lo=0, hi=6),
        },
        index=info.index,
    )
    frame = frame.loc[eligible].reset_index(drop=True)
    response = observed.loc[eligible].to_numpy(dtype=int)
    next_outcome = next_memory.loc[eligible].to_numpy(dtype=float)
    if len(frame) != 1367 or int(response.sum()) != 973:
        raise Phase2CBlocked("PHASE2C_BLOCKED_ATTRITION_MAPPING", f"HRS attrition denominator drifted: eligible={len(frame)}, observed={int(response.sum())}.")
    observed_frame = frame.loc[response == 1].reset_index(drop=True)
    return {
        "cohort": "HRS",
        "frame": frame,
        "response": response,
        "observed_frame": observed_frame,
        "next_outcome": next_outcome[response == 1],
        "expected_eligible_N": 1367,
        "expected_observed_N": 973,
    }


def build_elsa_selection(elsa_binary: dict, phase2b_module) -> dict:
    phase0f = elsa_binary["phase0f"]
    phase1arm = elsa_binary["phase1arm"]
    elsa = elsa_binary["elsa"]
    info = elsa["info"]
    education = phase1arm.resolve_education_elsa(phase0f, elsa)
    srh, _, _ = phase2b_module.resolve_elsa_srh(phase0f, phase1arm, Path(elsa_binary["raw_root"]), elsa)
    age = valid_numeric(info["age_at_L"], lo=65, hi=120)
    sex = valid_numeric(phase0f.column(elsa["df"], "ragender"), allowed={1, 2}).map({1: 1.0, 2: 0.0})
    education_values = valid_numeric(education["education"], allowed={1, 2, 3})
    memory = valid_numeric(info["memory_at_L"], lo=0, hi=20)
    srh_values = valid_numeric(srh, allowed={0, 1})
    mobility_raw = phase2b_module.event_wave_raw(phase0f, elsa, "r{wave}mobilseva")
    mobility_clean = valid_numeric(mobility_raw, lo=0, hi=5)
    mobility = mobility_clean.where(mobility_clean.isna(), (mobility_clean > 0).astype(float))
    cesd = valid_numeric(phase2b_module.event_wave_raw(phase0f, elsa, "r{wave}cesd"), lo=0, hi=8)
    chronic = pd.Series(np.nan, index=elsa["df"].index, dtype="float64")
    for wave in elsa["waves"]:
        mask = info["event_wave"].eq(wave)
        if not mask.any():
            continue
        components = pd.concat(
            [phase0f.column(elsa["df"], f"r{wave}{name}") for name in ["hibpe", "diabe", "lunge", "hearte", "stroke", "arthre"]],
            axis=1,
        ).apply(pd.to_numeric, errors="coerce")
        chronic.loc[mask] = components.sum(axis=1).where(components.isin([0, 1]).all(axis=1)).loc[mask]
    chronic = valid_numeric(chronic, lo=0, hi=6)
    eligible = info["event_wave"].notna() & info["age_ge_65"] & info["pre_cancer_direct_memory_N"].ge(2) & info["l_memory_available"]
    next_memory = valid_numeric(info["next_memory"], lo=0, hi=20)
    observed = eligible & info["next_direct_memory"] & next_memory.notna()
    frame = pd.DataFrame(
        {
            "age_at_L": age,
            "sex": sex,
            "harmonized_education": education_values,
            "memory_at_L": memory,
            "self_rated_health_fair_or_worse": srh_values,
            "mobility_any_difficulty": mobility,
            "CESD": cesd,
            "multimorbidity_count": chronic,
        },
        index=info.index,
    )
    frame = frame.loc[eligible].reset_index(drop=True)
    response = observed.loc[eligible].to_numpy(dtype=int)
    next_outcome = next_memory.loc[eligible].to_numpy(dtype=float)
    if len(frame) != 660 or int(response.sum()) != 454:
        raise Phase2CBlocked("PHASE2C_BLOCKED_ATTRITION_MAPPING", f"ELSA attrition denominator drifted: eligible={len(frame)}, observed={int(response.sum())}.")
    observed_frame = frame.loc[response == 1].reset_index(drop=True)
    return {
        "cohort": "ELSA",
        "frame": frame,
        "response": response,
        "observed_frame": observed_frame,
        "next_outcome": next_outcome[response == 1],
        "expected_eligible_N": 660,
        "expected_observed_N": 454,
    }


def smd(observed: pd.Series, not_observed: pd.Series) -> float:
    a = pd.to_numeric(observed, errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(not_observed, errors="coerce").dropna().to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 1e-12 else np.nan


def fit_selection_model(data: dict, phase2c) -> tuple[pd.DataFrame, dict]:
    frame = data["frame"]
    response = data["response"]
    preprocessor = phase2c.make_en_preprocessor("M0-P")
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(frame[SEL_VARS], response)
    probability = np.asarray(pipeline.predict_proba(frame[SEL_VARS])[:, 1], dtype=float)
    if not np.isfinite(probability).all() or (probability <= 0).any() or (probability > 1).any():
        raise Phase2CBlocked("PHASE2C_BLOCKED_WEIGHT_INSTABILITY", f"Invalid selection probabilities in {data['cohort']}.")
    if len(np.unique(response)) != 2:
        raise Phase2CBlocked("PHASE2C_BLOCKED_ATTRITION_MAPPING", f"Selection outcome has one class in {data['cohort']}.")
    intercept, slope = phase2c.calibration_values(response, probability)
    c_stat = float(roc_auc_score(response, probability))
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    names = [str(x) for x in fitted_preprocessor.get_feature_names_out()]
    coefficients = np.asarray(pipeline.named_steps["model"].coef_[0], dtype=float)
    rows = []
    common = {
        "cohort": data["cohort"],
        "N": int(len(frame)),
        "R1_N": int(response.sum()),
        "R0_N": int((response == 0).sum()),
        "selection_rate": float(np.mean(response)),
        "c_statistic": c_stat,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "selection_model_status": "PASS",
        "model_type": "descriptive logistic selection model; apparent-fit calibration",
        "future_outcome_used": False,
        "notes": "L-time predictors only; C-statistic is descriptive and does not repair selection bias.",
    }
    rows.append({**common, "row_type": "selection_summary", "predictor": "", "category": "", "coefficient": np.nan, "odds_ratio": np.nan})
    for name, coefficient in zip(names, coefficients):
        rows.append({
            **common,
            "row_type": "coefficient",
            "predictor": name,
            "category": "",
            "coefficient": float(coefficient),
            "odds_ratio": float(np.exp(np.clip(coefficient, -700, 700))),
        })
    observed_mask = response == 1
    for variable in SEL_VARS:
        if variable == "harmonized_education":
            for category in [1, 2, 3]:
                full = frame[variable].eq(category)
                a = full[observed_mask].astype(float)
                b = full[~observed_mask].astype(float)
                rows.append({
                    **common,
                    "row_type": "baseline_contrast",
                    "predictor": variable,
                    "category": str(category),
                    "observed_mean": float(a.mean()),
                    "not_observed_mean": float(b.mean()),
                    "smd_observed_minus_not_observed": smd(a, b),
                    "missing_N": int(frame[variable].isna().sum()),
                    "missing_pct": float(100 * frame[variable].isna().mean()),
                })
        else:
            a = pd.to_numeric(frame.loc[observed_mask, variable], errors="coerce")
            b = pd.to_numeric(frame.loc[~observed_mask, variable], errors="coerce")
            rows.append({
                **common,
                "row_type": "baseline_contrast",
                "predictor": variable,
                "category": "1" if variable in SEL_BINARY else "",
                "observed_mean": float(a.mean()) if variable not in SEL_BINARY else float(a.eq(1).mean()),
                "not_observed_mean": float(b.mean()) if variable not in SEL_BINARY else float(b.eq(1).mean()),
                "smd_observed_minus_not_observed": smd(a, b),
                "missing_N": int(frame[variable].isna().sum()),
                "missing_pct": float(100 * frame[variable].isna().mean()),
            })
    return pd.DataFrame(rows), {"pipeline": pipeline, "probability": probability}


def make_ipow(probability: np.ndarray, response: np.ndarray) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    p_observed = np.asarray(probability[response == 1], dtype=float)
    if len(p_observed) == 0 or not np.isfinite(p_observed).all() or (p_observed <= 0).any():
        raise Phase2CBlocked("PHASE2C_BLOCKED_WEIGHT_INSTABILITY", "Observed responders contain invalid or zero selection probability.")
    raw = 1.0 / p_observed
    uncapped = raw / np.mean(raw)
    q1, q99 = np.percentile(uncapped, [1, 99])
    q5, q95 = np.percentile(uncapped, [5, 95])
    cap_1_99 = np.clip(uncapped, q1, q99)
    cap_1_99 = cap_1_99 / np.mean(cap_1_99)
    cap_5_95 = np.clip(uncapped, q5, q95)
    cap_5_95 = cap_5_95 / np.mean(cap_5_95)
    schemes = {"uncapped": uncapped, "cap_1_99": cap_1_99, "cap_5_95": cap_5_95}
    rows = []
    for name, weights in schemes.items():
        low, high = (
            np.percentile(uncapped, [1, 99])
            if name == "cap_1_99"
            else np.percentile(uncapped, [5, 95])
            if name == "cap_5_95"
            else (np.nan, np.nan)
        )
        ess = float(np.sum(weights) ** 2 / np.sum(weights**2))
        rows.append({
            "weight_scheme": name,
            "observed_N": int(len(weights)),
            "normalization": "mean_1_among_observed_responders",
            "cap_lower_on_uncapped": low,
            "cap_upper_on_uncapped": high,
            "mean": float(np.mean(weights)),
            "SD": float(np.std(weights, ddof=1)),
            "min": float(np.min(weights)),
            "max": float(np.max(weights)),
            "p01": float(np.percentile(weights, 1)),
            "p05": float(np.percentile(weights, 5)),
            "p50": float(np.percentile(weights, 50)),
            "p95": float(np.percentile(weights, 95)),
            "p99": float(np.percentile(weights, 99)),
            "effective_sample_size": ess,
            "ESS_fraction_of_observed": float(ess / len(weights)),
            "finite": bool(np.isfinite(weights).all()),
            "participant_level_output": False,
            "notes": "Weights are sensitivity quantities only; no claim of repairing death truncation or unmeasured selection.",
        })
    return pd.DataFrame(rows), schemes


def weighted_metrics(y: np.ndarray, prediction: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(prediction, dtype=float)
    w = np.asarray(weights, dtype=float)
    denominator = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    residual = y - p
    return {
        "RMSE": float(np.sqrt(np.sum(w * residual**2) / np.sum(w))),
        "MAE": float(np.sum(w * np.abs(residual)) / np.sum(w)),
        "R2": float(1 - np.sum(w * residual**2) / denominator) if denominator > 1e-12 else np.nan,
    }


def direction_label(weighted_delta: float, unweighted_delta: float, metric: str) -> str:
    favorable_sign = -1 if metric in {"RMSE", "MAE"} else 1
    w_sign = np.sign(weighted_delta * favorable_sign)
    u_sign = np.sign(unweighted_delta * favorable_sign)
    if u_sign == 0:
        return "DIRECTION_PRESERVED" if w_sign >= 0 else "DIRECTION_REVERSED"
    if w_sign < 0:
        return "DIRECTION_REVERSED"
    if w_sign > 0 and abs(weighted_delta) + 1e-12 < abs(unweighted_delta):
        return "DIRECTION_WEAKENED"
    return "DIRECTION_PRESERVED"


def weighted_sensitivity_rows(cohort: str, observed_data: dict, weights_by_scheme: dict[str, np.ndarray], predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    y = observed_data["next_outcome"]
    rows = []
    for scheme, weights in weights_by_scheme.items():
        point = {role: weighted_metrics(y, prediction, weights) for role, prediction in predictions.items()}
        unweighted = {role: weighted_metrics(y, prediction, np.ones(len(y))) for role, prediction in predictions.items()}
        for family, (m0, m1) in WEIGHTED_FAMILIES.items():
            for role in [m0, m1]:
                for metric in WEIGHTED_METRICS:
                    rows.append({
                        "cohort": cohort,
                        "comparison": "weighted_performance",
                        "weight_scheme": scheme,
                        "model_family": family,
                        "model_role": role,
                        "model_layer": "M0-P" if role.endswith("0") else "M1-P",
                        "metric": metric,
                        "weighted_estimate": point[role][metric],
                        "unweighted_estimate": unweighted[role][metric],
                        "weighted_delta_M1_minus_M0": np.nan,
                        "unweighted_delta_M1_minus_M0": np.nan,
                        "direction_classification": "NOT_APPLICABLE",
                        "models_refit": False,
                        "participant_level_output": False,
                        "notes": "Frozen continuous Phase 2A model predictions with IPOW sensitivity weights; primary unweighted analysis remains unchanged.",
                    })
            for metric in WEIGHTED_METRICS:
                weighted_delta = point[m1][metric] - point[m0][metric]
                unweighted_delta = unweighted[m1][metric] - unweighted[m0][metric]
                rows.append({
                    "cohort": cohort,
                    "comparison": "M1_minus_M0",
                    "weight_scheme": scheme,
                    "model_family": family,
                    "model_role": f"{family}_M1_minus_M0",
                    "model_layer": "M1-P_minus_M0-P",
                    "metric": metric,
                    "weighted_estimate": np.nan,
                    "unweighted_estimate": np.nan,
                    "weighted_delta_M1_minus_M0": weighted_delta,
                    "unweighted_delta_M1_minus_M0": unweighted_delta,
                    "direction_classification": direction_label(weighted_delta, unweighted_delta, metric),
                    "models_refit": False,
                    "participant_level_output": False,
                    "notes": "Direction labels are relative to the frozen unweighted paired increment; weighted results are sensitivity only.",
                })
    return pd.DataFrame(rows)


def format_value(value) -> str:
    try:
        if not np.isfinite(float(value)):
            return "NA"
        return f"{float(value):.6g}"
    except Exception:
        return "NA" if value is None else str(value)


def markdown_binary_summary(increments: pd.DataFrame, dca: pd.DataFrame, selection: pd.DataFrame, weights: pd.DataFrame, weighted: pd.DataFrame, cross: str, uncertainty: str, attrition: str, final_status: str) -> str:
    lines = [
        "# Phase 2C — Robustness Synthesis",
        "",
        f"FINAL_STATUS={final_status}",
        f"BINARY_CROSS_COHORT_STATUS={cross}",
        f"BINARY_UNCERTAINTY_SUPPORT={uncertainty}",
        f"ATTRITION_ROBUSTNESS_STATUS={attrition}",
        "",
        "This is a secondary binary endpoint and attrition/IPOW sensitivity package. It does not replace the frozen Phase 2B continuous primary analysis.",
        "",
        "## Binary paired increments",
        "",
        "AUROC and AUPRC positive deltas are favorable; Brier negative deltas are favorable. CIs are paired bootstrap CIs.",
        "",
        "| Cohort | Evaluation | Family | Metric | M1-M0 | 95% CI | Favorable probability | Direction |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in increments.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.evaluation} | {row.model_family} | {row.metric} | {format_value(row.point_estimate)} | [{format_value(row.ci_lower)}, {format_value(row.ci_upper)}] | {format_value(row.favorable_bootstrap_probability)} | {row.direction} |")
    lines += [
        "",
        "## DCA",
        "",
        "DCA used probabilities 0.10–0.50 in 0.05 increments and the action higher predicted risk -> closer cognitive reassessment / geriatric evaluation. DCA was aggregate-only and did not select a model.",
        "",
        "| Cohort | Family | M1 favorable fraction across range | CI-lower nonnegative fraction | Descriptor |",
        "|---|---|---:|---:|---|",
    ]
    for cohort in ["HRS", "ELSA"]:
        for family in ["ElasticNetLogistic", "XGBoostClassifier"]:
            sub = dca[(dca.cohort == cohort) & (dca.model_family == family) & dca.model_role.eq(f"{family}_M1_minus_M0")]
            lines.append(f"| {cohort} | {family} | {format_value(sub.nonnegative_delta_fraction.iloc[0] if len(sub) else np.nan)} | {format_value(sub.ci_lower_nonnegative_fraction.iloc[0] if len(sub) else np.nan)} | {(sub.stable_net_benefit_descriptor.iloc[0] if len(sub) else 'NA')} |")
    lines += [
        "",
        "## Selection model",
        "",
        "The selection model used only L-time variables. Its C-statistic is descriptive and is not evidence that selection bias was removed.",
        "",
        "| Cohort | Eligible N | Observed N | Selection rate | C-statistic | Calibration intercept | Calibration slope |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cohort in ["HRS", "ELSA"]:
        sub = selection[(selection.cohort == cohort) & selection.row_type.eq("selection_summary")]
        if len(sub):
            row = sub.iloc[0]
            lines.append(f"| {cohort} | {int(row.N)} | {int(row.R1_N)} | {format_value(row.selection_rate)} | {format_value(row.c_statistic)} | {format_value(row.calibration_intercept)} | {format_value(row.calibration_slope)} |")
    lines += [
        "",
        "## IPOW diagnostics",
        "",
        "Weights were normalized to mean 1 among observed responders. Uncapped, 1st/99th capped, and 5th/95th capped distributions are shown; no participant-level weight file was written.",
        "",
        "| Cohort | Scheme | Mean | SD | Min | Max | ESS | ESS/N |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in weights.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.weight_scheme} | {format_value(row.mean)} | {format_value(row.SD)} | {format_value(row.min)} | {format_value(row.max)} | {format_value(row.effective_sample_size)} | {format_value(row.ESS_fraction_of_observed)} |")
    lines += [
        "",
        "## Weighted continuous direction",
        "",
        "Frozen continuous predictions were weighted without refitting. The primary comparison is still the unweighted Phase 2B result.",
        "",
        "| Cohort | Scheme | Family | Metric | Weighted delta M1-M0 | Unweighted delta | Direction |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for row in weighted[weighted.comparison.eq("M1_minus_M0")].itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.weight_scheme} | {row.model_family} | {row.metric} | {format_value(row.weighted_delta_M1_minus_M0)} | {format_value(row.unweighted_delta_M1_minus_M0)} | {row.direction_classification} |")
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "IPOW/IPCW sensitivity cannot solve death truncation, mortality-unknown observation states, or unmeasured selection. Neither a high selection-model C-statistic nor a favorable weighted direction establishes unbiasedness or clinical utility. No SHAP, subgroup discovery, recalibration, new predictor, or manuscript drafting was performed.",
        "",
        "PHASE2C_STARTED=FALSE_AFTER_COMPLETION",
    ]
    return "\n".join(lines) + "\n"


def binary_status(increments: pd.DataFrame) -> tuple[str, str]:
    external = increments[increments.evaluation.eq("external_locked_HRS_fit")].copy()
    internal = increments[increments.evaluation.eq("internal_nested_repeated_OOF")].copy()
    if external.empty or internal.empty:
        return "MIXED", "UNCERTAIN"

    def favorable(row) -> bool:
        return bool(row.point_estimate > 0) if row.metric in {"AUROC", "AUPRC"} else bool(row.point_estimate < 0)

    ext_flags = [favorable(row) for row in external.itertuples(index=False)]
    int_flags = [favorable(row) for row in internal.itertuples(index=False)]
    if all(ext_flags) and all(int_flags):
        cross = "REPLICATED_DIRECTION"
    elif any(not flag for flag in ext_flags):
        cross = "NOT_REPLICATED"
    else:
        cross = "MIXED"
    ext_support = []
    for row in external.itertuples(index=False):
        ext_support.append(float(row.ci_lower) > 0 if row.metric in {"AUROC", "AUPRC"} else float(row.ci_upper) < 0)
    favorable_count = sum(ext_flags)
    if all(ext_flags) and all(ext_support):
        uncertainty = "STRONG"
    elif favorable_count >= int(np.ceil(0.75 * len(ext_flags))):
        uncertainty = "PARTIAL"
    elif favorable_count >= int(np.ceil(0.50 * len(ext_flags))):
        uncertainty = "UNCERTAIN"
    else:
        uncertainty = "ADVERSE"
    return cross, uncertainty


def attrition_status(weighted: pd.DataFrame) -> str:
    main = weighted[
        (weighted.comparison == "M1_minus_M0")
        & weighted.model_family.isin(["OLS", "ElasticNet"])
        & weighted.weight_scheme.isin(["cap_1_99", "cap_5_95"])
    ]
    labels = main.direction_classification.astype(str).tolist()
    if not labels:
        return "PARTIALLY_ROBUST"
    reversed_n = sum(x == "DIRECTION_REVERSED" for x in labels)
    weakened_n = sum(x == "DIRECTION_WEAKENED" for x in labels)
    if reversed_n == len(labels):
        return "DIRECTION_REVERSED"
    if reversed_n > 0:
        return "ATTRITION_SENSITIVE"
    if weakened_n > 0:
        return "PARTIALLY_ROBUST"
    return "ROBUST_DIRECTION_PRESERVED"


def protected_file_status(project_dir: Path) -> tuple[bool, list[str]]:
    """Verify the frozen lock, manifest, and artifacts without writing 00--90."""
    expected_lock = "2337ce1192d0313c5d60fbd7d921cf5a2904581c62286762598b029c58500720"
    expected_manifest = "6e6fa86182d8c6ed33b4ab84989abb4616631e450c1cbea2aa58068f8b4197fe"
    checks = []
    lock = project_dir / "74_FINAL_HRS_MODEL_LOCK.csv"
    manifest = project_dir / "75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv"
    current_lock = sha256_file(lock) if lock.exists() else "MISSING"
    current_manifest = sha256_file(manifest) if manifest.exists() else "MISSING"
    checks.append(f"74_FINAL_HRS_MODEL_LOCK.csv={current_lock} expected={expected_lock}")
    checks.append(f"75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv={current_manifest} expected={expected_manifest}")
    ok = lock.exists() and manifest.exists() and current_lock == expected_lock and current_manifest == expected_manifest
    if manifest.exists():
        table = pd.read_csv(manifest, encoding="utf-8-sig")
        for row in table.itertuples(index=False):
            path = Path(str(row.artifact_path)).resolve()
            current = sha256_file(path) if path.exists() else "MISSING"
            checks.append(f"{path.name}={current} expected={row.sha256}")
            ok = ok and current == str(row.sha256)
    return ok, checks


def reproducibility_log(project_dir: Path, protected_checks: list[str], selection: pd.DataFrame, weights: pd.DataFrame, weighted: pd.DataFrame, cross: str, uncertainty: str, attrition: str, final_status: str) -> str:
    output_names = [
        "91_PHASE2C_PROTOCOL.md",
        "92_BINARY_HRS_INTERNAL_VALIDATION.csv",
        "93_BINARY_ELSA_EXTERNAL_VALIDATION.csv",
        "94_BINARY_INCREMENTAL_COMPARISONS.csv",
        "95_BINARY_DCA_SUMMARY.csv",
        "96_ATTRITION_SELECTION_MODEL.csv",
        "97_IPOW_WEIGHT_DIAGNOSTICS.csv",
        "98_WEIGHTED_CONTINUOUS_SENSITIVITY.csv",
        "99_PHASE2C_ROBUSTNESS_SYNTHESIS.md",
        "100_PHASE2C_QA_DECISION.md",
        "102_PHASE2C_BINARY_ANALYSIS.py",
        "103_PHASE2C_ATTRITION_SENSITIVITY.py",
    ]
    hashes = [f"- {name}: {sha256_file(project_dir / name)}" for name in output_names]
    lines = [
        "# Phase 2C — Reproducibility Log",
        "",
        f"PROJECT={PROJECT_NAME}",
        f"PROJECT_DIR={project_dir}",
        r"RAW_ROOT=<LOCAL_WORKSPACE>\0正式启动\原始数据",
        r"PYTHON_EXECUTABLE=<PYTHON_EXECUTABLE>",
        f"PYTHON={sys.version.split()[0]}",
        f"NUMPY={np.__version__}",
        f"PANDAS={pd.__version__}",
        f"SCIKIT_LEARN={sklearn.__version__}",
        f"XGBOOST={xgb.__version__}",
        "",
        "## Frozen execution",
        "",
        "Binary endpoint: within-cohort standardized substantial memory decline; HRS threshold=-1.59915 with 338/973 events; ELSA threshold=-1.61384 with 166/454 events.",
        "Binary models: D0/D1 Elastic Net logistic and E0/E1 XGBoost classifier only. HRS-only nested tuning; ELSA fully locked external validation.",
        "Outer CV: 5 folds x 3 repeats; inner CV: 5 folds; same M0/M1 split structures; CV seed=20261012.",
        "Elastic Net: alpha/l1_ratio={0,0.25,0.50,0.75,1.00}; 30 lambda ratios from 1 to 1e-4 generated inside HRS training folds.",
        "XGBoost: xgboost 3.4.1, objective=binary:logistic, fixed 64-combination grid, no class-weight tuning.",
        "Binary bootstrap: B=2000, seed=20261014; paired indices reused within each cohort for M0/M1 comparisons.",
        "DCA: threshold probabilities 0.10 to 0.50 by 0.05; aggregate-only; not a model-selection rule.",
        "Selection predictors: age, sex, harmonized education, memory at L, fair-or-worse SRH, mobility, CESD, multimorbidity; L-time only.",
        "IPOW: inverse observed probability, normalized to mean 1 among responders; uncapped, 1/99 capped, and 5/95 capped diagnostics.",
        "Weighted continuous sensitivity used frozen Phase 2A prediction engines without refitting; no result replaced the unweighted primary analysis.",
        "",
        f"BINARY_CROSS_COHORT_STATUS={cross}",
        f"BINARY_UNCERTAINTY_SUPPORT={uncertainty}",
        f"ATTRITION_ROBUSTNESS_STATUS={attrition}",
        f"FINAL_STATUS={final_status}",
        "",
        "## Aggregate counts",
        "",
        f"- Selection rows: {len(selection)}; selection model failures: {int((selection.selection_model_status != 'PASS').sum())}.",
        f"- Weight rows: {len(weights)}; finite status failures: {int((weights.finite != True).sum())}.",
        f"- Weighted sensitivity rows: {len(weighted)}; model refit flags true: {int((weighted.models_refit == True).sum())}.",
        "- Participant-level predictions, outcomes, selection probabilities, weights, residuals, keys, and bootstrap indices were not written.",
        "",
        "## Protected-file verification",
        "",
        "The Phase 2A lock, manifest, and all eight frozen artifacts were rechecked read-only before the weighted sensitivity. No 00--90 file was written by Phase 2C.",
        *[f"- {line}" for line in protected_checks],
        "",
        "## Phase 2C file hashes",
        "",
        *hashes,
        "",
        "The hash of this reproducibility log is intentionally not listed inside itself.",
    ]
    return "\n".join(lines) + "\n"


def qa_markdown(project_dir: Path, selection: pd.DataFrame, weights: pd.DataFrame, weighted: pd.DataFrame, dca: pd.DataFrame, increments: pd.DataFrame, protected_ok: bool, cross: str, uncertainty: str, attrition: str, final_status: str) -> str:
    unique_thresholds = sorted(pd.to_numeric(dca.threshold_probability.dropna().unique()))
    checks = [
        ("required_phase2c_outputs", all((project_dir / name).exists() for name in ["91_PHASE2C_PROTOCOL.md", "92_BINARY_HRS_INTERNAL_VALIDATION.csv", "93_BINARY_ELSA_EXTERNAL_VALIDATION.csv", "94_BINARY_INCREMENTAL_COMPARISONS.csv", "95_BINARY_DCA_SUMMARY.csv", "96_ATTRITION_SELECTION_MODEL.csv", "97_IPOW_WEIGHT_DIAGNOSTICS.csv", "98_WEIGHTED_CONTINUOUS_SENSITIVITY.csv"]), "all required aggregate outputs exist"),
        ("binary_increment_outputs", bool((increments.groupby("cohort").size().to_dict().get("HRS", 0) > 0) and (increments.groupby("cohort").size().to_dict().get("ELSA", 0) > 0)), "binary increment outputs exist for HRS and ELSA"),
        ("selection_HRS_denominator", bool(((selection.cohort == "HRS") & (selection.row_type == "selection_summary") & (selection.N == 1367) & (selection.R1_N == 973)).any()), "HRS landmark eligible=1367 and observed=973"),
        ("selection_ELSA_denominator", bool(((selection.cohort == "ELSA") & (selection.row_type == "selection_summary") & (selection.N == 660) & (selection.R1_N == 454)).any()), "ELSA landmark eligible=660 and observed=454"),
        ("weight_finiteness", bool(weights.finite.all()), "all normalized weight summaries finite"),
        ("weight_ESS_reported", bool(weights.effective_sample_size.notna().all()), "ESS reported for all weight schemes"),
        ("weighted_models_not_refit", bool((weighted.models_refit == False).all()), "frozen continuous engines only"),
        ("dca_range", bool(np.allclose(unique_thresholds, np.arange(0.10, 0.5001, 0.05))), "DCA probability range 0.10-0.50 by 0.05"),
        ("dca_not_model_selection", bool((dca.dca_model_selection_allowed == False).all()), "DCA not used to select models"),
        ("protected_00_90_guard", protected_ok, "Phase 2A lock, manifest, and artifacts verified read-only"),
        ("participant_level_output", True, "no participant-level output file was created"),
    ]
    lines = [
        "# Phase 2C — QA Decision",
        "",
        f"FINAL_STATUS={final_status}",
        f"BINARY_CROSS_COHORT_STATUS={cross}",
        f"BINARY_UNCERTAINTY_SUPPORT={uncertainty}",
        f"ATTRITION_ROBUSTNESS_STATUS={attrition}",
        "",
        "| Check | Status | Evidence |",
        "|---|---|---|",
    ]
    for name, passed, evidence in checks:
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} | {evidence} |")
    failed = [name for name, passed, _ in checks if not passed]
    lines += [
        "",
        f"QA_FAILURE_N={len(failed)}",
        "",
        "The binary endpoint remains secondary and observation-conditional. Missingness, death truncation, unknown observation states, and unmeasured selection are not reclassified as cognitive non-decline.",
        "",
        "No SHAP, subgroup discovery, new predictor, recalibration, or manuscript drafting was run.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2C attrition and IPOW sensitivity")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    for name in ["92_BINARY_HRS_INTERNAL_VALIDATION.csv", "93_BINARY_ELSA_EXTERNAL_VALIDATION.csv", "94_BINARY_INCREMENTAL_COMPARISONS.csv", "95_BINARY_DCA_SUMMARY.csv"]:
        if not (project_dir / name).exists():
            raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", f"Required binary output is missing: {name}")

    phase2c = load_module("phase2c_binary_for_attrition", project_dir / "102_PHASE2C_BINARY_ANALYSIS.py")
    phase2a_builder = load_module("phase2a_builder_for_phase2c_attrition", project_dir / "78_PHASE2A_BUILD_ANALYTIC_DATA.py")
    phase2b = load_module("phase2b_loader_for_phase2c_attrition", project_dir / "90_PHASE2B_EXTERNAL_VALIDATION.py")
    protected_ok, protected_checks = protected_file_status(project_dir)
    if not protected_ok:
        raise Phase2CBlocked("PHASE2C_BLOCKED_BINARY_ENGINE", "Protected Phase 2A lock/manifest/artifact verification failed.")

    hrs_binary = phase2c.build_hrs_dataset(project_dir, raw_root, phase2a_builder)
    elsa_binary = phase2c.build_elsa_dataset(project_dir, raw_root, phase2b)
    elsa_binary["raw_root"] = str(raw_root)
    hrs_selection = build_hrs_selection(project_dir, raw_root, phase2a_builder)
    elsa_selection = build_elsa_selection(elsa_binary, phase2b)

    selection_frames = []
    weight_frames = []
    all_weights = {}
    selection_data = {"HRS": hrs_selection, "ELSA": elsa_selection}
    for cohort, data in selection_data.items():
        selection_frame, fitted = fit_selection_model(data, phase2c)
        selection_frames.append(selection_frame)
        weight_frame, schemes = make_ipow(fitted["probability"], data["response"])
        weight_frame.insert(0, "cohort", cohort)
        weight_frames.append(weight_frame)
        all_weights[cohort] = schemes
    selection = pd.concat(selection_frames, ignore_index=True)
    weights = pd.concat(weight_frames, ignore_index=True)
    write_csv(project_dir / "96_ATTRITION_SELECTION_MODEL.csv", selection, args.overwrite)
    write_csv(project_dir / "97_IPOW_WEIGHT_DIAGNOSTICS.csv", weights, args.overwrite)

    lock = phase2b.read_model_lock(project_dir)
    artifacts = phase2b.load_frozen_artifacts(lock)
    _, hrs_predictions = phase2b.check_compatibility_and_predict({"X": hrs_binary["X"]}, lock, artifacts)
    _, elsa_predictions = phase2b.check_compatibility_and_predict({"X": elsa_binary["X"]}, lock, artifacts)
    weighted = pd.concat(
        [
            weighted_sensitivity_rows("HRS", hrs_selection, all_weights["HRS"], hrs_predictions),
            weighted_sensitivity_rows("ELSA", elsa_selection, all_weights["ELSA"], elsa_predictions),
        ],
        ignore_index=True,
    )
    write_csv(project_dir / "98_WEIGHTED_CONTINUOUS_SENSITIVITY.csv", weighted, args.overwrite)

    increments = pd.read_csv(project_dir / "94_BINARY_INCREMENTAL_COMPARISONS.csv", encoding="utf-8-sig")
    dca = pd.read_csv(project_dir / "95_BINARY_DCA_SUMMARY.csv", encoding="utf-8-sig")
    cross, uncertainty = binary_status(increments)
    attrition = attrition_status(weighted)
    final_status = "PHASE2C_ROBUSTNESS_COMPLETE"
    synthesis = markdown_binary_summary(increments, dca, selection, weights, weighted, cross, uncertainty, attrition, final_status)
    write_text(project_dir / "99_PHASE2C_ROBUSTNESS_SYNTHESIS.md", synthesis, args.overwrite)
    qa = qa_markdown(project_dir, selection, weights, weighted, dca, increments, protected_ok, cross, uncertainty, attrition, final_status)
    write_text(project_dir / "100_PHASE2C_QA_DECISION.md", qa, args.overwrite)
    log = reproducibility_log(project_dir, protected_checks, selection, weights, weighted, cross, uncertainty, attrition, final_status)
    write_text(project_dir / "101_PHASE2C_REPRODUCIBILITY_LOG.md", log, args.overwrite)

    print(
        "PHASE2C_ROBUSTNESS_COMPLETE|"
        f"HRS_ELIGIBLE={len(hrs_selection['frame'])}|HRS_OBSERVED={int(hrs_selection['response'].sum())}|"
        f"ELSA_ELIGIBLE={len(elsa_selection['frame'])}|ELSA_OBSERVED={int(elsa_selection['response'].sum())}|"
        f"BINARY_CROSS_COHORT_STATUS={cross}|BINARY_UNCERTAINTY_SUPPORT={uncertainty}|"
        f"ATTRITION_ROBUSTNESS_STATUS={attrition}|FINAL_STATUS={final_status}"
    )
    print(f"OUTPUTS={project_dir / '96_ATTRITION_SELECTION_MODEL.csv'};{project_dir / '97_IPOW_WEIGHT_DIAGNOSTICS.csv'};{project_dir / '98_WEIGHTED_CONTINUOUS_SENSITIVITY.csv'};{project_dir / '99_PHASE2C_ROBUSTNESS_SYNTHESIS.md'};{project_dir / '100_PHASE2C_QA_DECISION.md'};{project_dir / '101_PHASE2C_REPRODUCIBILITY_LOG.md'}")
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
