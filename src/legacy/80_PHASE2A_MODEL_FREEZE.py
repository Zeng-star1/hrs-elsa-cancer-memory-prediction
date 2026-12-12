#!/usr/bin/env python3
"""Freeze the Phase 2A HRS models after internal validation.

This script is deliberately HRS-only.  It reads the in-memory HRS analytic
dataset through file 78 and aggregate validation tables from files 70--72;
it never reads ELSA outcomes, writes participant keys, or writes prediction
files.  The frozen models are saved without any participant-level data.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import statsmodels
import statsmodels.api as sm
import xgboost as xgb


ALLOW_ELSA_EVALUATION = False
PHASE2A_CV_SEED = 20261012
OLS_BOOTSTRAP_SEED = 20261010
EXPECTED_N = 973
EXPECTED_DF = {"M0-P": 9, "M1-P": 11}
M0_ROLE = {"M0-P": "A0", "M1-P": "A1"}
EN_ROLE = {"M0-P": "B0", "M1-P": "B1"}
XGB_ROLE = {"M0-P": "C0", "M1-P": "C1"}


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


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def dump_json(path: Path, payload: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Refusing to overwrite existing artifact without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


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


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "xgboost": xgb.__version__,
        "joblib": joblib.__version__,
    }


def read_validation_rows(path: Path, model_layer: str, family: str) -> pd.DataFrame:
    if not path.exists():
        fail(f"Validation result is missing: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"record_type", "model_layer"}
    missing = required.difference(frame.columns)
    if missing:
        fail(f"Validation result {path.name} lacks columns: {sorted(missing)}")
    if family == "OLS":
        rows = frame[(frame["record_type"] == "summary") & (frame["model_layer"] == model_layer)].copy()
        if len(rows) != 15:
            fail(f"Expected 15 OLS summary rows for {model_layer} in {path.name}, got {len(rows)}")
    else:
        if "fit_status" not in frame.columns:
            fail(f"Validation result {path.name} lacks columns: ['fit_status']")
        rows = frame[(frame["record_type"] == "outer_fold") & (frame["model_layer"] == model_layer)].copy()
        if len(rows) != 15:
            fail(f"Expected 15 outer rows for {model_layer} in {path.name}, got {len(rows)}")
    return rows


def choose_en(rows: pd.DataFrame) -> tuple[float, float, dict]:
    candidates = []
    for alpha, ratio in rows[["alpha_mix", "lambda_ratio"]].dropna().itertuples(index=False, name=None):
        candidates.append((round(float(alpha), 12), round(float(ratio), 12)))
    if len(candidates) != 15:
        fail("Elastic Net outer rows contain missing selected hyperparameters.")
    counts = Counter(candidates)
    max_count = max(counts.values())
    tied = [key for key, count in counts.items() if count == max_count]
    # Lower l1 mixing is simpler; a larger lambda ratio is stronger regularization.
    tied.sort(key=lambda key: (key[0], -key[1]))
    alpha, ratio = tied[0]
    return alpha, ratio, {"candidate_counts": {f"{a:.12g}|{r:.12g}": n for (a, r), n in sorted(counts.items())}, "mode_count": max_count}


def xgb_tie_key(params: dict) -> tuple:
    return (
        int(params["max_depth"]),
        int(params["n_estimators"]),
        -int(params["min_child_weight"]),
        float(params["learning_rate"]),
        float(params["subsample"]),
        float(params["colsample_bytree"]),
    )


def canonical_xgb(params: dict) -> dict:
    return {
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "min_child_weight": int(params["min_child_weight"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "n_estimators": int(params["n_estimators"]),
        "reg_lambda": float(params["reg_lambda"]),
        "gamma": float(params["gamma"]),
    }


def choose_xgb(rows: pd.DataFrame) -> tuple[dict, dict]:
    parsed = []
    for text in rows["chosen_hyperparameters"].dropna().tolist():
        parsed.append(canonical_xgb(json.loads(str(text))))
    if len(parsed) != 15:
        fail("XGBoost outer rows contain missing selected hyperparameters.")
    keys = [json.dumps(item, sort_keys=True, separators=(",", ":")) for item in parsed]
    counts = Counter(keys)
    max_count = max(counts.values())
    tied = [key for key, count in counts.items() if count == max_count]
    tied_params = [json.loads(key) for key in tied]
    tied_params.sort(key=xgb_tie_key)
    selected = tied_params[0]
    return selected, {"candidate_counts": {key: counts[key] for key in sorted(counts)}, "mode_count": max_count}


def en_preprocessor_metadata(pipeline) -> dict:
    pre = pipeline.named_steps["preprocessor"]
    result = {"feature_names_out": [str(x) for x in pre.get_feature_names_out()]}
    result["transformers"] = {}
    for name, transformer, columns in pre.transformers_:
        if name == "remainder":
            continue
        block = {"columns": [str(x) for x in columns]}
        if hasattr(transformer, "named_steps"):
            imputer = transformer.named_steps.get("imputer")
            if imputer is not None and hasattr(imputer, "statistics_"):
                block["imputation_statistics"] = [float(x) if np.isfinite(x) else None for x in imputer.statistics_]
            scaler = transformer.named_steps.get("scaler")
            if scaler is not None:
                block["scaler_mean"] = [float(x) for x in scaler.mean_]
                block["scaler_scale"] = [float(x) for x in scaler.scale_]
            onehot = transformer.named_steps.get("onehot")
            if onehot is not None:
                block["categories"] = [[float(x) for x in category] for category in onehot.categories_]
        result["transformers"][name] = block
    return result


def model_metadata_base(role: str, layer: str, predictors: list[str], predictor_df: int, validation_status: str) -> dict:
    return {
        "model_role": role,
        "model_layer": layer,
        "training_N": EXPECTED_N,
        "primary_outcome": "direct_next_wave_0_20_memory_continuous",
        "predictors": predictors,
        "predictor_df": predictor_df,
        "validation_status": validation_status,
        "random_seed": PHASE2A_CV_SEED,
        "contains_participant_ids": False,
        "allow_elsa_evaluation": False,
        "software_versions": software_versions(),
    }


def validation_status(outer_rows: pd.DataFrame, family: str) -> str:
    if family == "OLS":
        failures = int((pd.to_numeric(outer_rows["fit_failures"], errors="coerce").fillna(999) > 0).sum())
        finite = bool(np.isfinite(pd.to_numeric(outer_rows["point_estimate"], errors="coerce")).all())
        for column in ["ci_lower", "ci_upper"]:
            if column in outer_rows.columns:
                finite = finite and bool(np.isfinite(pd.to_numeric(outer_rows[column], errors="coerce")).all())
    else:
        failures = int((outer_rows["fit_status"].astype(str) != "PASS").sum())
        finite = True
        for column in ["RMSE", "MAE", "R2", "CITL", "calibration_slope"]:
            if column in outer_rows.columns:
                finite = finite and bool(np.isfinite(pd.to_numeric(outer_rows[column], errors="coerce")).all())
    if family == "XGBoost":
        return "STABLE" if failures / 15.0 <= 0.10 and finite else "NONLINEAR_MODEL_UNSTABLE"
    return "STABLE" if failures == 0 and finite else "UNSTABLE"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2A full-HRS model freeze")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if ALLOW_ELSA_EVALUATION:
        fail("ELSA evaluation is disabled by the Phase 2A code guard.")

    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    model_dir = project_dir / "phase2a_models"
    intermediate_dir = project_dir / "phase2a_intermediate"
    model_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    phase2a_reconstruction = load_module("phase2a_reconstruction_for_freeze", project_dir / "78_PHASE2A_BUILD_ANALYTIC_DATA.py")
    phase2a_validation = load_module("phase2a_validation_for_freeze", project_dir / "79_PHASE2A_INTERNAL_VALIDATION.py")
    data = phase2a_reconstruction.build_hrs_dataset(project_dir, raw_root)
    X = data["X"]
    y = np.asarray(data["y"], dtype=float)
    if len(y) != EXPECTED_N:
        fail(f"Phase 2A requires HRS N={EXPECTED_N}, got {len(y)}")
    identifier_names = {
        "id",
        "participant_id",
        "person_id",
        "hhidpn",
        "hhid",
        "household_id",
        "respondent_id",
    }
    normalized_columns = {str(column).strip().lower() for column in X.columns}
    if normalized_columns.intersection(identifier_names) or any(
        name.endswith("_id") or name.startswith("id_") for name in normalized_columns
    ):
        fail("Participant identifiers must not enter the Phase 2A model matrix.")

    validation_files = {
        "OLS": project_dir / "70_OLS_BOOTSTRAP_INTERNAL_VALIDATION.csv",
        "ElasticNet": project_dir / "71_ELASTIC_NET_NESTED_CV_RESULTS.csv",
        "XGBoost": project_dir / "72_XGBOOST_NESTED_CV_RESULTS.csv",
    }
    validation_rows = {
        family: {layer: read_validation_rows(path, layer, family) for layer in ["M0-P", "M1-P"]}
        for family, path in validation_files.items()
    }

    software = software_versions()
    lock_rows = []
    artifact_records = []

    def register_artifact(path: Path, role: str, family: str, artifact_type: str, file_format: str, layer: str) -> None:
        if not path.exists():
            fail(f"Expected model artifact was not created: {path}")
        artifact_records.append(
            {
                "artifact_path": str(path),
                "model_role": role,
                "model_family": family,
                "model_layer": layer,
                "artifact_type": artifact_type,
                "format": file_format,
                "sha256": sha256_file(path),
                "contains_participant_ids": False,
                "training_N": EXPECTED_N,
                "predictor_df": EXPECTED_DF[layer],
                "status": "PASS",
            }
        )

    for layer in ["M0-P", "M1-P"]:
        role = M0_ROLE[layer]
        predictors = list(phase2a_validation.FEATURES_BY_LAYER[layer])
        prep = phase2a_validation.DesignPreprocessor(layer)
        Xt = prep.fit_transform(X[predictors])
        design = sm.add_constant(Xt, has_constant="add")
        model = sm.OLS(y, design).fit()
        if len(model.params) != EXPECTED_DF[layer] + 1 or not np.isfinite(model.params).all():
            fail(f"OLS full-HRS fit failed for {role}.")
        artifact = model_dir / f"{role}_full_HRS_OLS.json"
        metadata = model_metadata_base(role, layer, predictors, EXPECTED_DF[layer], validation_status(validation_rows["OLS"][layer], "OLS"))
        metadata.update(
            {
                "model_family": "OLS",
                "encoding": "continuous_as_is; binary_0_1; education_reference_level_1_with_levels_2_3_dummies",
                "imputation_strategy": "HRS_DERIVED_SINGLE_SIMPLE_PREDICTOR_IMPUTATION",
                "imputation_parameters": prep.parameters,
                "coefficient_order": ["intercept", *prep.feature_names],
                "intercept": float(model.params[0]),
                "coefficients": {name: float(value) for name, value in zip(prep.feature_names, model.params[1:])},
                "fit_method": "statsmodels.api.OLS_on_full_HRS_design",
            }
        )
        dump_json(artifact, metadata, args.overwrite)
        register_artifact(artifact, role, "OLS", "fitted_model_and_metadata", "json", layer)
        lock_rows.append(
            {
                "model_role": role,
                "model_family": "OLS",
                "model_layer": layer,
                "training_N": EXPECTED_N,
                "primary_outcome": metadata["primary_outcome"],
                "predictors": json.dumps(predictors, ensure_ascii=False),
                "predictor_df": EXPECTED_DF[layer],
                "encoding": metadata["encoding"],
                "imputation_strategy": metadata["imputation_strategy"],
                "imputation_parameters": json.dumps(json_safe(prep.parameters), sort_keys=True),
                "hyperparameters": "none",
                "software_versions": json.dumps(software, sort_keys=True),
                "random_seed": PHASE2A_CV_SEED,
                "validation_status": metadata["validation_status"],
                "selection_source": "prespecified OLS family; no HRS best-model selection",
                "artifact_paths": str(artifact),
                "contains_participant_ids": False,
                "freeze_status": "FROZEN_FULL_HRS_N973",
            }
        )

    en_selection = {}
    for layer in ["M0-P", "M1-P"]:
        alpha_mix, lambda_ratio, selection_notes = choose_en(validation_rows["ElasticNet"][layer])
        predictors = list(phase2a_validation.FEATURES_BY_LAYER[layer])
        probe = phase2a_validation.make_en_preprocessor(layer)
        Xt_probe = np.asarray(probe.fit_transform(X[predictors], y), dtype=float)
        lambda_max = phase2a_validation.lambda_max_from_transformed(Xt_probe, y)
        lambda_value = float(lambda_max * lambda_ratio)
        pipeline = phase2a_validation.make_en_pipeline(layer, alpha_mix, lambda_value, PHASE2A_CV_SEED)
        pipeline.fit(X[predictors], y)
        role = EN_ROLE[layer]
        artifact = model_dir / f"{role}_full_HRS_ElasticNet.joblib"
        if artifact.exists() and not args.overwrite:
            fail(f"Refusing to overwrite existing artifact without --overwrite: {artifact}")
        en_pre_meta = en_preprocessor_metadata(pipeline)
        metadata = model_metadata_base(role, layer, predictors, EXPECTED_DF[layer], validation_status(validation_rows["ElasticNet"][layer], "ElasticNet"))
        metadata.update(
            {
                "model_family": "ElasticNet",
                "encoding": "continuous_median_impute_then_standardize; binary_mode_impute; education_reference_level_1_one_hot_levels_2_3",
                "imputation_strategy": "HRS_DERIVED_SINGLE_SIMPLE_PREDICTOR_IMPUTATION",
                "imputation_parameters": en_pre_meta,
                "alpha_mix_l1_ratio": alpha_mix,
                "lambda_ratio": lambda_ratio,
                "lambda_max_full_HRS": lambda_max,
                "lambda_value_full_HRS": lambda_value,
                "selection_rule": "most_frequent_outer_fold_pair; ties lower alpha_mix then larger lambda_ratio",
                "selection_notes": selection_notes,
                "fit_method": "sklearn_Pipeline_ElasticNet_on_full_HRS",
            }
        )
        if artifact.exists() and args.overwrite:
            artifact.unlink()
        joblib.dump({"model_role": role, "pipeline": pipeline, "metadata": metadata}, artifact, compress=3)
        register_artifact(artifact, role, "ElasticNet", "fitted_pipeline_and_metadata", "joblib", layer)
        en_selection[layer] = {"alpha_mix": alpha_mix, "lambda_ratio": lambda_ratio, "lambda_max": lambda_max, "lambda_value": lambda_value}
        lock_rows.append(
            {
                "model_role": role,
                "model_family": "ElasticNet",
                "model_layer": layer,
                "training_N": EXPECTED_N,
                "primary_outcome": metadata["primary_outcome"],
                "predictors": json.dumps(predictors, ensure_ascii=False),
                "predictor_df": EXPECTED_DF[layer],
                "encoding": metadata["encoding"],
                "imputation_strategy": metadata["imputation_strategy"],
                "imputation_parameters": json.dumps(json_safe(en_pre_meta), ensure_ascii=False, sort_keys=True),
                "hyperparameters": json.dumps({"alpha_mix_l1_ratio": alpha_mix, "lambda_ratio": lambda_ratio, "lambda_max_full_HRS": lambda_max, "lambda_value_full_HRS": lambda_value}, sort_keys=True),
                "software_versions": json.dumps(software, sort_keys=True),
                "random_seed": PHASE2A_CV_SEED,
                "validation_status": metadata["validation_status"],
                "selection_source": "most frequent prespecified outer-fold nested-CV combination",
                "artifact_paths": str(artifact),
                "contains_participant_ids": False,
                "freeze_status": "FROZEN_FULL_HRS_N973",
            }
        )

    xgb_selection = {}
    for layer in ["M0-P", "M1-P"]:
        selected, selection_notes = choose_xgb(validation_rows["XGBoost"][layer])
        predictors = list(phase2a_validation.FEATURES_BY_LAYER[layer])
        prep = phase2a_validation.DesignPreprocessor(layer)
        Xt = prep.fit_transform(X[predictors])
        model = phase2a_validation.xgb_candidate(selected, early_stopping=False, seed=PHASE2A_CV_SEED)
        model.fit(Xt, y, verbose=False)
        role = XGB_ROLE[layer]
        model_artifact = model_dir / f"{role}_full_HRS_XGBoost.json"
        prep_artifact = model_dir / f"{role}_full_HRS_preprocessing.json"
        if model_artifact.exists() and not args.overwrite:
            fail(f"Refusing to overwrite existing artifact without --overwrite: {model_artifact}")
        if prep_artifact.exists() and not args.overwrite:
            fail(f"Refusing to overwrite existing artifact without --overwrite: {prep_artifact}")
        model.save_model(str(model_artifact))
        status = validation_status(validation_rows["XGBoost"][layer], "XGBoost")
        metadata = model_metadata_base(role, layer, predictors, EXPECTED_DF[layer], status)
        metadata.update(
            {
                "model_family": "XGBoost",
                "encoding": "continuous_as_is; binary_0_1; education_reference_level_1_with_levels_2_3_dummies",
                "imputation_strategy": "HRS_DERIVED_SINGLE_SIMPLE_PREDICTOR_IMPUTATION",
                "imputation_parameters": prep.parameters,
                "feature_names_after_preprocessing": prep.feature_names,
                "hyperparameters": {**selected, "objective": "reg:squarederror", "early_stopping": False, "n_jobs": 1},
                "selection_rule": "most_frequent_outer_fold_combination; ties simpler_then_stronger_regularization",
                "selection_notes": selection_notes,
                "fit_method": "xgboost_XGBRegressor_on_full_HRS_without_outer_test_or_early_stopping",
            }
        )
        dump_json(prep_artifact, metadata, args.overwrite)
        register_artifact(model_artifact, role, "XGBoost", "fitted_booster", "xgboost_json", layer)
        register_artifact(prep_artifact, role, "XGBoost", "preprocessing_and_metadata", "json", layer)
        xgb_selection[layer] = selected
        lock_rows.append(
            {
                "model_role": role,
                "model_family": "XGBoost",
                "model_layer": layer,
                "training_N": EXPECTED_N,
                "primary_outcome": metadata["primary_outcome"],
                "predictors": json.dumps(predictors, ensure_ascii=False),
                "predictor_df": EXPECTED_DF[layer],
                "encoding": metadata["encoding"],
                "imputation_strategy": metadata["imputation_strategy"],
                "imputation_parameters": json.dumps(json_safe(prep.parameters), sort_keys=True),
                "hyperparameters": json.dumps(metadata["hyperparameters"], sort_keys=True),
                "software_versions": json.dumps(software, sort_keys=True),
                "random_seed": PHASE2A_CV_SEED,
                "validation_status": status,
                "selection_source": "most frequent prespecified outer-fold nested-CV combination",
                "artifact_paths": f"{model_artifact};{prep_artifact}",
                "contains_participant_ids": False,
                "freeze_status": "FROZEN_FULL_HRS_N973",
            }
        )

    lock_path = project_dir / "74_FINAL_HRS_MODEL_LOCK.csv"
    manifest_path = project_dir / "75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv"
    write_csv(lock_path, pd.DataFrame(lock_rows), args.overwrite)
    write_csv(manifest_path, pd.DataFrame(artifact_records), args.overwrite)

    print(
        "PHASE2A_MODEL_FREEZE_COMPLETE|"
        f"N={EXPECTED_N}|"
        f"ARTIFACTS={len(artifact_records)}|"
        f"OLS_STATUS={validation_status(validation_rows['OLS']['M0-P'], 'OLS')},{validation_status(validation_rows['OLS']['M1-P'], 'OLS')}|"
        f"EN_STATUS={validation_status(validation_rows['ElasticNet']['M0-P'], 'ElasticNet')},{validation_status(validation_rows['ElasticNet']['M1-P'], 'ElasticNet')}|"
        f"XGB_STATUS={validation_status(validation_rows['XGBoost']['M0-P'], 'XGBoost')},{validation_status(validation_rows['XGBoost']['M1-P'], 'XGBoost')}"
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
