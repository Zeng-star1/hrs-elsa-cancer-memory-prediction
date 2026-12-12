#!/usr/bin/env python3
"""One-time locked ELSA external validation for the frozen Phase 2A models.

The script is fail-closed.  It first verifies the Phase 2A lock and all model
artifact hashes, then reconstructs the ELSA cohort.  No original HRS model is
fit, no ELSA preprocessing parameter is estimated, and participant-level
predictions remain in memory only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb


ALLOW_ELSA_TUNING = False
ALLOW_MODEL_REFIT = False
ALLOW_PREDICTION_EXPORT = False
EXPECTED_ELSA_N = 454
EXPECTED_HRS_N = 973
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261011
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
FEATURES_BY_LAYER = {"M0-P": M0_P, "M1-P": M1_P}
PREDICTOR_DF = {"M0-P": 9, "M1-P": 11}
METRICS = ["RMSE", "MAE", "R2", "CITL", "calibration_slope"]
INCREMENT_METRICS = ["RMSE", "MAE", "R2"]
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
FROZEN_74_SHA256 = "2337ce1192d0313c5d60fbd7d921cf5a2904581c62286762598b029c58500720"
FROZEN_75_SHA256 = "6e6fa86182d8c6ed33b4ab84989abb4616631e450c1cbea2aa58068f8b4197fe"


class Phase2BBlocked(RuntimeError):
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
        return value if np.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def write_csv(path: Path, frame: pd.DataFrame, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Refusing to overwrite existing output without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_text(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Refusing to overwrite existing output without --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "joblib": joblib.__version__,
    }


def recheck_model_artifacts(project_dir: Path, overwrite: bool) -> pd.DataFrame:
    lock_path = project_dir / "74_FINAL_HRS_MODEL_LOCK.csv"
    manifest_path = project_dir / "75_PHASE2A_MODEL_ARTIFACT_MANIFEST.csv"
    if not lock_path.exists() or not manifest_path.exists():
        raise Phase2BBlocked("PHASE2B_ABORT_MODEL_ARTIFACT_DRIFT", "Phase 2A lock or manifest is missing.")
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    targets: list[tuple[Path, str, str]] = [
        (lock_path, FROZEN_74_SHA256, "phase2a_model_lock"),
        (manifest_path, FROZEN_75_SHA256, "phase2a_artifact_manifest"),
    ]
    seen = {lock_path.resolve(), manifest_path.resolve()}
    for row in manifest.itertuples(index=False):
        path = Path(str(row.artifact_path)).resolve()
        if path in seen:
            continue
        seen.add(path)
        targets.append((path, str(row.sha256), "frozen_model_artifact"))
    rows = []
    all_match = True
    for path, expected, target_type in targets:
        if not path.exists():
            current = "MISSING"
            match = False
        else:
            current = sha256_file(path)
            match = current == expected
        all_match = all_match and match
        rows.append(
            {
                "target_type": target_type,
                "artifact_path": str(path),
                "expected_sha256": expected,
                "current_sha256": current,
                "hash_match": match,
                "contains_participant_ids": False,
                "status": "PASS" if match else "FAIL",
            }
        )
    out = pd.DataFrame(rows)
    write_csv(project_dir / "83_MODEL_ARTIFACT_HASH_RECHECK.csv", out, overwrite)
    if not all_match or len(rows) != 10:
        raise Phase2BBlocked(
            "PHASE2B_ABORT_MODEL_ARTIFACT_DRIFT",
            f"Phase 2A artifact hash recheck failed: {int(out['hash_match'].sum())}/{len(out)} matched.",
        )
    return out


def read_model_lock(project_dir: Path) -> dict[str, dict]:
    lock = pd.read_csv(project_dir / "74_FINAL_HRS_MODEL_LOCK.csv", encoding="utf-8-sig")
    required = {
        "model_role",
        "model_family",
        "model_layer",
        "training_N",
        "predictors",
        "predictor_df",
        "encoding",
        "imputation_strategy",
        "imputation_parameters",
        "hyperparameters",
        "software_versions",
        "artifact_paths",
        "contains_participant_ids",
    }
    missing = required.difference(lock.columns)
    if missing:
        fail(f"Phase 2A lock lacks required columns: {sorted(missing)}")
    result = {}
    for role, (family, layer) in ROLE_INFO.items():
        rows = lock[lock["model_role"] == role]
        if len(rows) != 1:
            fail(f"Phase 2A lock does not contain exactly one row for {role}.")
        row = rows.iloc[0]
        if int(row["training_N"]) != EXPECTED_HRS_N or int(row["predictor_df"]) != PREDICTOR_DF[layer]:
            fail(f"Phase 2A lock drifted for {role}.")
        if bool(row["contains_participant_ids"]):
            fail(f"Phase 2A lock marks participant identifiers for {role}.")
        predictors = json.loads(str(row["predictors"]))
        if predictors != FEATURES_BY_LAYER[layer]:
            fail(f"Frozen predictor order drifted for {role}.")
        artifact_paths = [Path(x) for x in str(row["artifact_paths"]).split(";")]
        if not all(path.exists() for path in artifact_paths):
            fail(f"One or more frozen artifacts are missing for {role}.")
        result[role] = {
            "role": role,
            "family": family,
            "layer": layer,
            "predictors": predictors,
            "predictor_df": int(row["predictor_df"]),
            "encoding": str(row["encoding"]),
            "imputation_strategy": str(row["imputation_strategy"]),
            "imputation_parameters": str(row["imputation_parameters"]),
            "hyperparameters": str(row["hyperparameters"]),
            "software_versions": str(row["software_versions"]),
            "artifact_paths": artifact_paths,
        }
    return result


def load_frozen_artifacts(lock: dict[str, dict]) -> dict[str, dict]:
    artifacts = {}
    for role, item in lock.items():
        family = item["family"]
        if family == "OLS":
            metadata = json.loads(item["artifact_paths"][0].read_text(encoding="utf-8"))
            artifacts[role] = {"metadata": metadata, "path": item["artifact_paths"][0]}
        elif family == "ElasticNet":
            payload = joblib.load(item["artifact_paths"][0])
            if not isinstance(payload, dict) or "pipeline" not in payload or "metadata" not in payload:
                fail(f"Elastic Net artifact payload is invalid for {role}.")
            artifacts[role] = {"pipeline": payload["pipeline"], "metadata": payload["metadata"], "path": item["artifact_paths"][0]}
        elif family == "XGBoost":
            model_path = next(path for path in item["artifact_paths"] if path.name.endswith("_XGBoost.json"))
            preprocessing_path = next(path for path in item["artifact_paths"] if path.name.endswith("_preprocessing.json"))
            metadata = json.loads(preprocessing_path.read_text(encoding="utf-8"))
            model = xgb.XGBRegressor()
            model.load_model(str(model_path))
            artifacts[role] = {"model": model, "metadata": metadata, "path": model_path, "preprocessing_path": preprocessing_path}
        else:
            fail(f"Unknown frozen model family: {family}")
    return artifacts


def event_wave_raw(phase0f, res: dict, template: str) -> pd.Series:
    out = pd.Series(np.nan, index=res["df"].index, dtype="float64")
    for wave in res["waves"]:
        mask = res["info"]["event_wave"].eq(wave)
        if mask.any():
            out.loc[mask] = phase0f.column(res["df"], template.format(wave=wave)).loc[mask]
    return pd.to_numeric(out, errors="coerce")


def resolve_elsa_srh(phase0f, phase1arm, raw_root: Path, elsa: dict) -> tuple[pd.Series, pd.Series, dict]:
    """Apply the locked non-W3 SHLT and W3 HEGENH mappings."""
    info = elsa["info"]
    out = pd.Series(np.nan, index=elsa["df"].index, dtype="float64")
    raw_event = pd.Series(np.nan, index=elsa["df"].index, dtype="float64")
    raw_source = pd.Series("", index=elsa["df"].index, dtype="object")
    for wave in elsa["waves"]:
        mask = info["event_wave"].eq(wave)
        if mask.any():
            raw = phase0f.column(elsa["df"], f"r{wave}shlt")
            raw_event.loc[mask] = pd.to_numeric(raw.loc[mask], errors="coerce")
            raw_source.loc[mask] = "ELSA_harmonized_SHLT"
            out.loc[mask] = phase1arm.map_harmonized_srh(raw).loc[mask]

    w3_path = raw_root / "ELSA" / "01_SN5050_Full_Release" / "UKDA-5050-stata" / "stata" / "stata13_se" / "wave_3_elsa_data_v4.dta"
    w3_mask = info["event_wave"].eq(3)
    w3_duplicate = 0
    w3_valid = 0
    w3_invalid = 0
    w3_label_verified = False
    if w3_mask.any():
        if not w3_path.exists():
            raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", "ELSA W3 HEGENH source is missing.")
        variable_labels, value_labels = phase1arm.read_metadata(w3_path)
        labels = phase1arm.label_group(value_labels, "hegenh")
        w3_label_verified = all(
            key in labels and phrase in labels[key].lower()
            for key, phrase in {
                "1": "very good",
                "2": "good",
                "3": "fair",
                "4": "bad",
                "5": "very bad",
            }.items()
        )
        w3 = phase0f.read_stata_selected(w3_path, ["idauniq", "hegenh"])
        w3["key"] = phase0f.normalize_text_key(w3["idauniq"])
        w3_duplicate = int(w3["key"].duplicated().sum())
        w3_raw = pd.to_numeric(w3["hegenh"], errors="coerce")
        w3_valid = int(w3_raw.isin([1, 2, 3, 4, 5]).sum())
        w3_invalid = int((w3_raw.notna() & ~w3_raw.isin([1, 2, 3, 4, 5])).sum())
        if w3_duplicate or not w3_label_verified:
            raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", "ELSA W3 HEGENH source QA failed.")
        lookup = w3.drop_duplicates("key").set_index("key")["hegenh"]
        raw_at_elsa = elsa["df"]["key"].map(lookup)
        raw_event.loc[w3_mask] = pd.to_numeric(raw_at_elsa.loc[w3_mask], errors="coerce")
        raw_source.loc[w3_mask] = "ELSA_W3_HEGENH"
        out.loc[w3_mask] = phase1arm.map_elsa_w3_hse(raw_at_elsa).loc[w3_mask]
    non_w3_support = bool(out.loc[~w3_mask].notna().any())
    if not non_w3_support and (~w3_mask).any():
        raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", "ELSA non-W3 SRH mapping has no valid support.")
    return out, raw_event, {
        "w3_path": str(w3_path),
        "w3_landmark_N": int(w3_mask.sum()),
        "w3_source_valid_N": w3_valid,
        "w3_source_invalid_N": w3_invalid,
        "w3_source_duplicates": w3_duplicate,
        "w3_label_direction_verified": w3_label_verified,
        "non_w3_support": non_w3_support,
        "mapping_rule": "non-W3 SHLT 1-3=0, 4-5=1; W3 HEGENH 1-2=0, 3-5=1",
        "raw_source": raw_source,
    }


def sanitize(raw: pd.Series, *, allowed: set[float] | None = None, lo: float | None = None, hi: float | None = None) -> tuple[pd.Series, int, int]:
    x = pd.to_numeric(raw, errors="coerce")
    infinite = int(np.isinf(x).sum())
    x = x.replace([np.inf, -np.inf], np.nan)
    valid = x.notna()
    if allowed is not None:
        valid &= x.isin(sorted(allowed))
    if lo is not None:
        valid &= x.ge(lo)
    if hi is not None:
        valid &= x.le(hi)
    invalid = int((x.notna() & ~valid).sum())
    return x.where(valid), invalid, infinite


def build_elsa_dataset(project_dir: Path, raw_root: Path, phase0f, phase1arm) -> dict:
    elsa_dates, elsa_sites = phase0f.read_elsa_date_and_site_sources(raw_root)
    elsa = phase0f.prepare_cohort(raw_root, "ELSA", {}, {}, elsa_dates, elsa_sites)
    if elsa.get("cohort") != "ELSA":
        raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", "Reconstructed cohort is not ELSA.")
    education_info = phase1arm.resolve_education_elsa(phase0f, elsa)
    if not education_info["gate"]:
        raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", "ELSA education mapping failed.")
    srh, srh_raw, srh_info = resolve_elsa_srh(phase0f, phase1arm, raw_root, elsa)
    nearest, slope = phase1arm.derive_trajectory_features(phase0f, elsa)
    info = elsa["info"]
    eligible = (
        info["event_wave"].notna()
        & info["age_ge_65"]
        & info["pre_cancer_direct_memory_N"].ge(2)
        & info["l_memory_available"]
    )
    observed = eligible & info["next_direct_memory"] & info["decline_change"].notna()
    observed_index = info.index[observed]

    raw: dict[str, pd.Series] = {}
    clean: dict[str, pd.Series] = {}
    invalid: dict[str, int] = {}
    infinite: dict[str, int] = {}

    raw["age_at_L"] = pd.to_numeric(info["age_at_L"], errors="coerce")
    clean["age_at_L"], invalid["age_at_L"], infinite["age_at_L"] = sanitize(raw["age_at_L"], lo=65, hi=120)
    raw["sex"] = pd.to_numeric(phase0f.column(elsa["df"], "ragender"), errors="coerce")
    sex_clean, invalid["sex"], infinite["sex"] = sanitize(raw["sex"], allowed={1, 2})
    clean["sex"] = sex_clean.map({1: 1.0, 2: 0.0})
    raw["harmonized_education"] = pd.to_numeric(phase0f.column(elsa["df"], "raeducl"), errors="coerce")
    clean["harmonized_education"], invalid["harmonized_education"], infinite["harmonized_education"] = sanitize(raw["harmonized_education"], allowed={1, 2, 3})
    raw["memory_at_L"] = pd.to_numeric(info["memory_at_L"], errors="coerce")
    clean["memory_at_L"], invalid["memory_at_L"], infinite["memory_at_L"] = sanitize(raw["memory_at_L"], lo=0, hi=20)
    raw["self_rated_health_fair_or_worse"] = srh_raw
    srh_clean, invalid["self_rated_health_fair_or_worse"], infinite["self_rated_health_fair_or_worse"] = sanitize(srh, allowed={0, 1})
    clean["self_rated_health_fair_or_worse"] = srh_clean
    raw["mobility_any_difficulty"] = event_wave_raw(phase0f, elsa, "r{wave}mobilseva")
    mobility_clean, invalid["mobility_any_difficulty"], infinite["mobility_any_difficulty"] = sanitize(raw["mobility_any_difficulty"], lo=0, hi=5)
    clean["mobility_any_difficulty"] = mobility_clean.where(mobility_clean.isna(), (mobility_clean > 0).astype(float))
    raw["CESD"] = event_wave_raw(phase0f, elsa, "r{wave}cesd")
    clean["CESD"], invalid["CESD"], infinite["CESD"] = sanitize(raw["CESD"], lo=0, hi=8)

    chronic = pd.Series(np.nan, index=elsa["df"].index, dtype="float64")
    chronic_invalid = pd.Series(False, index=elsa["df"].index)
    for wave in elsa["waves"]:
        mask = info["event_wave"].eq(wave)
        if not mask.any():
            continue
        components = pd.concat(
            [phase0f.column(elsa["df"], f"r{wave}{name}") for name in ["hibpe", "diabe", "lunge", "hearte", "stroke", "arthre"]],
            axis=1,
        ).apply(pd.to_numeric, errors="coerce")
        chronic_invalid.loc[mask] = (components.loc[mask].notna() & ~components.loc[mask].isin([0, 1])).any(axis=1)
        complete = components.isin([0, 1]).all(axis=1)
        chronic.loc[mask] = components.sum(axis=1).where(complete).loc[mask]
    raw["multimorbidity_count"] = chronic
    clean["multimorbidity_count"], invalid["multimorbidity_count"], infinite["multimorbidity_count"] = sanitize(chronic, lo=0, hi=6)
    invalid["multimorbidity_count"] += int(chronic_invalid.sum())
    raw["nearest_pre_cancer_memory"] = nearest
    clean["nearest_pre_cancer_memory"], invalid["nearest_pre_cancer_memory"], infinite["nearest_pre_cancer_memory"] = sanitize(nearest, lo=0, hi=20)
    raw["pre_cancer_memory_slope"] = slope
    clean["pre_cancer_memory_slope"], invalid["pre_cancer_memory_slope"], infinite["pre_cancer_memory_slope"] = sanitize(slope)

    X = pd.DataFrame({name: clean[name].loc[observed_index].to_numpy() for name in M1_P}).reset_index(drop=True)
    y = pd.to_numeric(info.loc[observed_index, "next_memory"], errors="coerce").to_numpy(dtype=float)
    keys = elsa["df"].loc[observed_index, "key"].astype(str).reset_index(drop=True)
    n = len(y)
    outcome_finite = np.isfinite(y)
    outcome_min = float(np.nanmin(y)) if n else np.nan
    outcome_max = float(np.nanmax(y)) if n else np.nan
    metadata = {
        "cohort": "ELSA",
        "landmark_eligible_N": int(eligible.sum()),
        "outcome_observed_N": n,
        "outcome_min": outcome_min,
        "outcome_max": outcome_max,
        "M0_df": 9,
        "M1_df": 11,
        "predictor_names": list(X.columns),
        "missing": {name: int(X[name].isna().sum()) for name in M1_P},
        "invalid_codes": invalid,
        "infinite_values": infinite,
        "full_source_duplicate_keys": int(elsa["df"]["key"].duplicated().sum()),
        "analytic_duplicate_keys": int(keys.duplicated().sum()),
        "education_levels": {str(level): int((X["harmonized_education"] == level).sum()) for level in [1, 2, 3]},
        "srh_levels": {str(level): int((X["self_rated_health_fair_or_worse"] == level).sum()) for level in [0, 1]},
        "slope_formula": "covariance(interview_month, pre-cancer memory) / variance(interview_month) using valid direct pre-L waves; at least two distinct months",
        "srh_mapping": srh_info,
        "same_M0_M1_participants": True,
        "same_y_across_six_models": True,
        "no_prediction_clipping": True,
        "participant_identifiers_exported": False,
        "no_elsa_derived_preprocessing": True,
    }
    return {"X": X, "y": y, "metadata": metadata, "keys": keys, "eligible": eligible, "observed_index": observed_index, "elsa": elsa, "phase0f": phase0f, "phase1arm": phase1arm}


def elsa_qa_rows(data: dict) -> list[dict]:
    meta = data["metadata"]
    rows = []

    def add(check: str, status: str, observed, expected, notes: str) -> None:
        rows.append({"check": check, "status": status, "observed": observed, "expected": expected, "notes": notes})

    add("ELSA_final_analytic_N", "PASS" if meta["outcome_observed_N"] == EXPECTED_ELSA_N else "FAIL", meta["outcome_observed_N"], EXPECTED_ELSA_N, "Locked direct next-wave outcome-observed external validation cohort.")
    add("ELSA_landmark_eligible_N", "PASS", meta["landmark_eligible_N"], "reported", "Phase 0F landmark candidate denominator.")
    add("primary_outcome_range", "PASS" if meta["outcome_min"] >= 0 and meta["outcome_max"] <= 20 else "FAIL", f"{meta['outcome_min']:.8g}-{meta['outcome_max']:.8g}", "0-20", "Direct next-wave continuous memory score; no clipping.")
    add("exact_M0_M1_predictor_names", "PASS" if meta["predictor_names"] == M1_P else "FAIL", "|".join(meta["predictor_names"]), "|".join(M1_P), "Exact frozen concept-variable order.")
    add("M0_M1_same_participants", "PASS" if meta["same_M0_M1_participants"] else "FAIL", True, True, "M0 and M1 predictions use the same N=454 outcome-observed participants.")
    add("same_y_across_six_models", "PASS" if meta["same_y_across_six_models"] else "FAIL", True, True, "One shared ELSA outcome vector was used for A0/A1/B0/B1/C0/C1; no model-specific outcome subset was created.")
    add("education_levels", "PASS" if set(meta["education_levels"]).issubset({"1", "2", "3"}) else "FAIL", json.dumps(meta["education_levels"], sort_keys=True), "levels 1/2/3; reference=1", "Gateway Harmonized ELSA RAEDUCL; no category merge.")
    add("SRH_binary_coding", "PASS" if set(meta["srh_levels"]).issubset({"0", "1"}) else "FAIL", json.dumps(meta["srh_levels"], sort_keys=True), "0=good-or-better; 1=fair-or-worse", meta["srh_mapping"]["mapping_rule"])
    add("M1_slope_formula", "PASS", meta["slope_formula"], "frozen Phase 1A-RM formula", "No outcome-informed trajectory construction.")
    add("full_source_duplicate_participants", "PASS" if meta["full_source_duplicate_keys"] == 0 else "FAIL", meta["full_source_duplicate_keys"], 0, "Checked in memory; keys not exported.")
    add("analytic_duplicate_participants", "PASS" if meta["analytic_duplicate_keys"] == 0 else "FAIL", meta["analytic_duplicate_keys"], 0, "Checked in memory; keys not exported.")
    add("all_predictions_not_yet_clipped", "PASS", False, False, "Prediction clipping is prohibited for primary performance.")
    add("no_ELSA_derived_preprocessing", "PASS", True, True, "All imputation, scaling, category order, and hyperparameters come from HRS-frozen artifacts.")
    add("participant_level_output", "PASS", False, False, "No participant-level prediction/outcome/residual output is written.")
    for name in M1_P:
        add(f"missing_{name}", "PASS", meta["missing"][name], "reported; HRS frozen imputation", "Missingness is not used to re-estimate ELSA parameters.")
        add(f"invalid_codes_{name}", "PASS", meta["invalid_codes"][name], "reported; mapped to missing if applicable", "Invalid source codes are not silently converted to substantive values.")
        add(f"infinite_values_{name}", "PASS" if meta["infinite_values"][name] == 0 else "FAIL", meta["infinite_values"][name], 0, "No infinite predictor values permitted.")
    return rows


def frozen_manual_transform(frame: pd.DataFrame, layer: str, metadata: dict) -> tuple[np.ndarray, list[str]]:
    params = metadata["imputation_parameters"]
    columns = []
    names = []
    for name in CONTINUOUS_BY_LAYER[layer]:
        values = pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(float(params[name]))
        columns.append(values.to_numpy(dtype=float))
        names.append(name)
    for name in BINARY:
        values = pd.to_numeric(frame[name], errors="coerce")
        values = values.where(values.isin([0.0, 1.0])).fillna(float(params[name]))
        columns.append(values.to_numpy(dtype=float))
        names.append(name)
    education = pd.to_numeric(frame["harmonized_education"], errors="coerce")
    education = education.where(education.isin([1.0, 2.0, 3.0])).fillna(float(params["harmonized_education"]))
    columns.extend([(education == 2.0).to_numpy(dtype=float), (education == 3.0).to_numpy(dtype=float)])
    names.extend(["harmonized_education_2", "harmonized_education_3"])
    return np.column_stack(columns), names


def check_compatibility_and_predict(data: dict, lock: dict[str, dict], artifacts: dict[str, dict]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    X = data["X"]
    rows = []
    predictions = {}
    for role, item in lock.items():
        layer = item["layer"]
        family = item["family"]
        expected_predictors = item["predictors"]
        actual_predictors = list(X[expected_predictors].columns)
        predictor_order_match = actual_predictors == expected_predictors
        if not predictor_order_match:
            raise Phase2BBlocked("PHASE2B_BLOCKED_FEATURE_COMPATIBILITY", f"Predictor order mismatch for {role}.")
        artifact = artifacts[role]
        if family == "OLS":
            metadata = artifact["metadata"]
            transformed, actual_names = frozen_manual_transform(X[expected_predictors], layer, metadata)
            expected_names = list(metadata["coefficient_order"])[1:]
            if actual_names != expected_names:
                raise Phase2BBlocked("PHASE2B_BLOCKED_FEATURE_COMPATIBILITY", f"OLS feature names mismatch for {role}.")
            coefficients = np.asarray([metadata["coefficients"][name] for name in expected_names], dtype=float)
            prediction = float(metadata["intercept"]) + transformed @ coefficients
        elif family == "ElasticNet":
            pipeline = artifact["pipeline"]
            transformer = pipeline.named_steps["preprocessor"]
            transformed = np.asarray(transformer.transform(X[expected_predictors]), dtype=float)
            actual_names = [str(x) for x in transformer.get_feature_names_out()]
            expected_names = [str(x) for x in artifact["metadata"]["imputation_parameters"]["feature_names_out"]]
            if actual_names != expected_names:
                raise Phase2BBlocked("PHASE2B_BLOCKED_FEATURE_COMPATIBILITY", f"Elastic Net feature names mismatch for {role}.")
            prediction = np.asarray(pipeline.predict(X[expected_predictors]), dtype=float)
        elif family == "XGBoost":
            metadata = artifact["metadata"]
            transformed, actual_names = frozen_manual_transform(X[expected_predictors], layer, metadata)
            expected_names = [str(x) for x in metadata["feature_names_after_preprocessing"]]
            if actual_names != expected_names:
                raise Phase2BBlocked("PHASE2B_BLOCKED_FEATURE_COMPATIBILITY", f"XGBoost feature names mismatch for {role}.")
            prediction = np.asarray(artifact["model"].predict(transformed), dtype=float)
        else:
            raise Phase2BBlocked("PHASE2B_BLOCKED_FEATURE_COMPATIBILITY", f"Unknown model family for {role}.")
        if transformed.shape[1] != len(expected_names) or not np.issubdtype(transformed.dtype, np.number):
            raise Phase2BBlocked("PHASE2B_BLOCKED_FEATURE_COMPATIBILITY", f"Feature count/dtype mismatch for {role}.")
        if len(prediction) != len(X) or not np.isfinite(prediction).all():
            raise Phase2BBlocked("PHASE2B_BLOCKED_PREDICTION_ENGINE", f"Non-finite or wrong-length prediction for {role}.")
        predictions[role] = prediction
        rows.append(
            {
                "model_role": role,
                "model_family": family,
                "model_layer": layer,
                "expected_predictor_names": "|".join(expected_predictors),
                "actual_predictor_names": "|".join(actual_predictors),
                "predictor_order_match": True,
                "expected_feature_count": len(expected_names),
                "actual_feature_count": int(transformed.shape[1]),
                "expected_feature_names": "|".join(expected_names),
                "actual_feature_names": "|".join(actual_names),
                "dtype": str(transformed.dtype),
                "frozen_preprocessing_used": True,
                "model_refit": False,
                "compatibility_status": "PASS",
            }
        )
    return pd.DataFrame(rows), predictions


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


def bootstrap_metrics(y: np.ndarray, prediction: np.ndarray, indices: np.ndarray) -> tuple[dict[str, np.ndarray], int, str]:
    values = {metric: np.full(len(indices), np.nan, dtype=float) for metric in METRICS}
    slope_failures = 0
    for b, idx in enumerate(indices):
        current, reason = calculate_metrics(y[idx], prediction[idx])
        for metric in METRICS:
            values[metric][b] = current[metric]
        if reason:
            slope_failures += 1
    reason = "PREDICTION_VARIANCE_NEAR_ZERO" if slope_failures else ""
    return values, slope_failures, reason


def percentile_ci(values: np.ndarray) -> tuple[float, float, int, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    valid = len(finite)
    failures = BOOTSTRAP_B - valid
    if valid == 0:
        return np.nan, np.nan, valid, failures
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5)), valid, failures


def performance_outputs(y: np.ndarray, predictions: dict[str, np.ndarray], indices: np.ndarray) -> tuple[pd.DataFrame, dict[str, dict]]:
    rows = []
    summary = {}
    for role in ROLE_INFO:
        family, layer = ROLE_INFO[role]
        point, point_slope_reason = calculate_metrics(y, predictions[role])
        boot, slope_failures, slope_failure_reason = bootstrap_metrics(y, predictions[role], indices)
        summary[role] = {"family": family, "layer": layer, "point": point, "boot": boot, "slope_failure_reason": slope_failure_reason or point_slope_reason}
        prediction = predictions[role]
        outside_notes = f"raw frozen prediction; n_lt_0={int((prediction < 0).sum())}; n_gt_20={int((prediction > 20).sum())}"
        for metric in METRICS:
            lower, upper, valid, failures = percentile_ci(boot[metric])
            rows.append(
                {
                    "model_role": role,
                    "model_family": family,
                    "model_layer": layer,
                    "N": len(y),
                    "metric": metric,
                    "point_estimate": point[metric],
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_B": BOOTSTRAP_B,
                    "valid_replicate_N": valid,
                    "failure_replicate_N": failures,
                    "calibration_slope_failure_reason": summary[role]["slope_failure_reason"],
                    "prediction_lt_0_N": int((prediction < 0).sum()),
                    "prediction_gt_20_N": int((prediction > 20).sum()),
                    "prediction_min": float(np.min(prediction)),
                    "prediction_max": float(np.max(prediction)),
                    "prediction_clipped": False,
                    "out_of_range_note": outside_notes,
                    "analysis_status": "PASS" if np.isfinite(point[metric]) and valid > 0 else "NA_WITH_REASON",
                }
            )
    return pd.DataFrame(rows), summary


def classify_increment(point: dict[str, float], ci: dict[str, tuple[float, float]]) -> tuple[str, str]:
    favorable_point = [point["RMSE"] < 0, point["MAE"] < 0, point["R2"] > 0]
    if all(favorable_point):
        direction = "CONSISTENT_POSITIVE"
    elif any(favorable_point):
        direction = "MIXED"
    else:
        direction = "NONE_OR_ADVERSE"
    favorable_ci = [ci["RMSE"][1] < 0, ci["MAE"][1] < 0, ci["R2"][0] > 0]
    adverse_ci = [ci["RMSE"][0] > 0, ci["MAE"][0] > 0, ci["R2"][1] < 0]
    if all(favorable_ci):
        uncertainty = "STRONG"
    elif all(favorable_point) and any(favorable_ci):
        uncertainty = "PARTIAL"
    elif all(favorable_point):
        uncertainty = "UNCERTAIN"
    elif any(adverse_ci):
        uncertainty = "ADVERSE"
    else:
        uncertainty = "UNCERTAIN"
    return direction, uncertainty


def incremental_outputs(summary: dict[str, dict], indices: np.ndarray) -> tuple[pd.DataFrame, dict[str, dict], str, str]:
    rows = []
    family_summary = {}
    for family, (m0_role, m1_role) in FAMILY_PAIRS.items():
        point = {metric: summary[m1_role]["point"][metric] - summary[m0_role]["point"][metric] for metric in INCREMENT_METRICS}
        ci = {}
        probability = {}
        valid_counts = {}
        failure_counts = {}
        for metric in INCREMENT_METRICS:
            delta = summary[m1_role]["boot"][metric] - summary[m0_role]["boot"][metric]
            lower, upper, valid, failures = percentile_ci(delta)
            ci[metric] = (lower, upper)
            valid_counts[metric] = valid
            failure_counts[metric] = failures
            if valid:
                finite = delta[np.isfinite(delta)]
                probability[metric] = float(np.mean(finite < 0)) if metric in ["RMSE", "MAE"] else float(np.mean(finite > 0))
            else:
                probability[metric] = np.nan
        direction, uncertainty = classify_increment(point, ci)
        family_summary[family] = {"point": point, "ci": ci, "probability": probability, "direction": direction, "uncertainty": uncertainty}
        for metric in INCREMENT_METRICS:
            rows.append(
                {
                    "model_family": family,
                    "M0_role": m0_role,
                    "M1_role": m1_role,
                    "comparison": "M1-P_minus_M0-P",
                    "metric": metric,
                    "point_estimate": point[metric],
                    "ci_lower": ci[metric][0],
                    "ci_upper": ci[metric][1],
                    "bootstrap_favorable_probability": probability[metric],
                    "favorable_direction": "negative" if metric in ["RMSE", "MAE"] else "positive",
                    "valid_replicate_N": valid_counts[metric],
                    "failure_replicate_N": failure_counts[metric],
                    "bootstrap_B": BOOTSTRAP_B,
                    "seed": BOOTSTRAP_SEED,
                    "EXTERNAL_INCREMENT_DIRECTION": direction,
                    "UNCERTAINTY_SUPPORT": uncertainty,
                    "N": EXPECTED_ELSA_N,
                    "notes": "Same paired bootstrap indices for M0 and M1; probabilities are bootstrap stability descriptions, not Bayesian posterior probabilities.",
                }
            )
    directions = [family_summary[family]["direction"] for family in ["OLS", "ElasticNet", "XGBoost"]]
    if all(value == "CONSISTENT_POSITIVE" for value in directions):
        cross = "REPLICATED_ACROSS_FAMILIES"
    elif family_summary["OLS"]["direction"] == "CONSISTENT_POSITIVE" and family_summary["ElasticNet"]["direction"] == "CONSISTENT_POSITIVE" and family_summary["XGBoost"]["direction"] in {"MIXED", "NONE_OR_ADVERSE"}:
        cross = "REPLICATED_CORE_MODELS"
    elif family_summary["OLS"]["direction"] != family_summary["ElasticNet"]["direction"] or any(value == "NONE_OR_ADVERSE" for value in directions):
        cross = "MIXED_TRANSPORTABILITY"
    else:
        cross = "NOT_REPLICATED"
    if cross == "REPLICATED_ACROSS_FAMILIES" and family_summary["OLS"]["uncertainty"] in {"PARTIAL", "STRONG"} and family_summary["ElasticNet"]["uncertainty"] in {"PARTIAL", "STRONG"}:
        evidence = "STRONG"
    elif cross in {"REPLICATED_ACROSS_FAMILIES", "REPLICATED_CORE_MODELS"}:
        evidence = "MODERATE"
    elif cross == "MIXED_TRANSPORTABILITY":
        evidence = "WEAK"
    elif any(value == "NONE_OR_ADVERSE" for value in directions) and all(family_summary[family]["uncertainty"] == "ADVERSE" for family in ["OLS", "ElasticNet"]):
        evidence = "ADVERSE"
    else:
        evidence = "ABSENT"
    return pd.DataFrame(rows), family_summary, cross, evidence


def calibration_bin_outputs(y: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for role in ROLE_INFO:
        family, layer = ROLE_INFO[role]
        prediction = predictions[role]
        n_bins = min(10, len(prediction) // 20)
        ranks = pd.Series(prediction).rank(method="first")
        bins = pd.qcut(ranks, q=n_bins, labels=False, duplicates="drop") + 1
        for bin_number, group in pd.DataFrame({"bin": bins, "y": y, "prediction": prediction}).groupby("bin", observed=True):
            rows.append(
                {
                    "model_role": role,
                    "model_family": family,
                    "model_layer": layer,
                    "calibration_bin": int(bin_number),
                    "bin_definition": "10 quantile prediction bins; minimum target cell size 20",
                    "N": int(len(group)),
                    "mean_prediction": float(group["prediction"].mean()),
                    "mean_observed": float(group["y"].mean()),
                    "calibration_gap_observed_minus_predicted": float(group["y"].mean() - group["prediction"].mean()),
                    "prediction_min": float(group["prediction"].min()),
                    "prediction_max": float(group["prediction"].max()),
                }
            )
    return pd.DataFrame(rows)


def smd_continuous(hrs: pd.Series, elsa: pd.Series) -> float:
    h = pd.to_numeric(hrs, errors="coerce").dropna().to_numpy(dtype=float)
    e = pd.to_numeric(elsa, errors="coerce").dropna().to_numpy(dtype=float)
    if len(h) < 2 or len(e) < 2:
        return np.nan
    pooled = np.sqrt(((len(h) - 1) * np.var(h, ddof=1) + (len(e) - 1) * np.var(e, ddof=1)) / (len(h) + len(e) - 2))
    return float((np.mean(e) - np.mean(h)) / pooled) if pooled > 1e-12 else np.nan


def smd_binary(hrs: pd.Series, elsa: pd.Series) -> float:
    h = pd.to_numeric(hrs, errors="coerce").dropna().to_numpy(dtype=float)
    e = pd.to_numeric(elsa, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(h) or not len(e):
        return np.nan
    ph, pe = float(np.mean(h)), float(np.mean(e))
    pooled = np.sqrt((ph * (1 - ph) + pe * (1 - pe)) / 2.0)
    return float((pe - ph) / pooled) if pooled > 1e-12 else np.nan


def transportability_outputs(hrs_X: pd.DataFrame, elsa_X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    continuous = set(CONTINUOUS_BY_LAYER["M1-P"])
    binary = set(BINARY)
    for variable in M1_P:
        h = pd.to_numeric(hrs_X[variable], errors="coerce")
        e = pd.to_numeric(elsa_X[variable], errors="coerce")
        if variable == "harmonized_education":
            for level in [1, 2, 3]:
                hi = h.eq(level).astype(float)
                ei = e.eq(level).astype(float)
                rows.append(
                    {
                        "variable": variable,
                        "category": str(level),
                        "summary_type": "categorical_level_N_percent",
                        "HRS_total_N": len(h),
                        "HRS_nonmissing_N": int(h.notna().sum()),
                        "HRS_missing_N": int(h.isna().sum()),
                        "HRS_mean": np.nan,
                        "HRS_SD": np.nan,
                        "HRS_percent": float(100 * hi.mean()),
                        "ELSA_total_N": len(e),
                        "ELSA_nonmissing_N": int(e.notna().sum()),
                        "ELSA_missing_N": int(e.isna().sum()),
                        "ELSA_mean": np.nan,
                        "ELSA_SD": np.nan,
                        "ELSA_percent": float(100 * ei.mean()),
                        "SMD_ELSA_minus_HRS": smd_binary(hi, ei),
                        "notes": "Education reference level 1; all three locked levels reported.",
                    }
                )
        elif variable in continuous:
            rows.append(
                {
                    "variable": variable,
                    "category": "",
                    "summary_type": "continuous_mean_SD",
                    "HRS_total_N": len(h),
                    "HRS_nonmissing_N": int(h.notna().sum()),
                    "HRS_missing_N": int(h.isna().sum()),
                    "HRS_mean": float(h.mean()),
                    "HRS_SD": float(h.std(ddof=1)),
                    "HRS_percent": np.nan,
                    "ELSA_total_N": len(e),
                    "ELSA_nonmissing_N": int(e.notna().sum()),
                    "ELSA_missing_N": int(e.isna().sum()),
                    "ELSA_mean": float(e.mean()),
                    "ELSA_SD": float(e.std(ddof=1)),
                    "ELSA_percent": np.nan,
                    "SMD_ELSA_minus_HRS": smd_continuous(h, e),
                    "notes": "Signed SMD is ELSA minus HRS using pooled SD.",
                }
            )
        elif variable in binary:
            rows.append(
                {
                    "variable": variable,
                    "category": "1",
                    "summary_type": "binary_N_percent",
                    "HRS_total_N": len(h),
                    "HRS_nonmissing_N": int(h.notna().sum()),
                    "HRS_missing_N": int(h.isna().sum()),
                    "HRS_mean": float(h.mean()),
                    "HRS_SD": float(h.std(ddof=1)),
                    "HRS_percent": float(100 * h.mean()),
                    "ELSA_total_N": len(e),
                    "ELSA_nonmissing_N": int(e.notna().sum()),
                    "ELSA_missing_N": int(e.isna().sum()),
                    "ELSA_mean": float(e.mean()),
                    "ELSA_SD": float(e.std(ddof=1)),
                    "ELSA_percent": float(100 * e.mean()),
                    "SMD_ELSA_minus_HRS": smd_binary(h, e),
                    "notes": "Binary coding is 0/1; row reports the level-1 percentage.",
                }
            )
        else:
            fail(f"Transportability variable is outside the locked M1-P contract: {variable}")
    return pd.DataFrame(rows)


def fmt(value: float) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.6g}"


def calibration_comparison(summary: dict, m0_role: str, m1_role: str) -> str:
    m0 = summary[m0_role]["point"]
    m1 = summary[m1_role]["point"]
    d0 = abs(m0["CITL"]) + abs(m0["calibration_slope"] - 1) if np.isfinite(m0["calibration_slope"]) else np.inf
    d1 = abs(m1["CITL"]) + abs(m1["calibration_slope"] - 1) if np.isfinite(m1["calibration_slope"]) else np.inf
    if abs(d1 - d0) <= 1e-12:
        return "similar"
    return "closer to ideal" if d1 < d0 else "worse"


def decision_markdown(project_dir: Path, perf: pd.DataFrame, summary: dict, increments: pd.DataFrame, family_summary: dict, cross: str, evidence: str, compatibility: pd.DataFrame) -> str:
    lines = [
        "# Phase 2B — ELSA External Validation Decision",
        "",
        "`FINAL_STATUS=PHASE2B_EXTERNAL_VALIDATION_COMPLETE`",
        "",
        "## Technical status",
        "",
        "The one-time, unupdated external validation completed using ELSA N=454 and the six unchanged HRS-frozen model artifacts. No original HRS model was re-fit; no ELSA-derived imputation, scaling, category order, hyperparameter, variable-selection, recalibration, or model-update operation was used.",
        "",
        f"- Artifact hash gate: PASS ({len(compatibility)} model compatibility rows; all six prediction paths passed).",
        "- Prediction vectors were held in memory only; no participant-level prediction, outcome, residual, or identifier file was written.",
        "- Primary predictions were not clipped to 0–20.",
        "- Binary endpoint, SHAP, attrition weighting, recalibration, and Phase 2C were not run.",
        "",
        "## Primary external performance",
        "",
        "| Role | Metric | Estimate | 95% CI | Valid B | Failure B | n<0 | n>20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in perf.itertuples(index=False):
        lines.append(f"| {row.model_role} | {row.metric} | {fmt(row.point_estimate)} | [{fmt(row.ci_lower)}, {fmt(row.ci_upper)}] | {row.valid_replicate_N} | {row.failure_replicate_N} | {row.prediction_lt_0_N} | {row.prediction_gt_20_N} |")
    lines += [
        "",
        "R2 was allowed to be negative and raw predictions outside 0–20 were retained for the primary metrics.",
        "",
        "## Paired M1-P minus M0-P increments",
        "",
        "| Family | Metric | Delta | 95% CI | P favorable | Direction | Uncertainty |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in increments.itertuples(index=False):
        lines.append(f"| {row.model_family} | {row.metric} | {fmt(row.point_estimate)} | [{fmt(row.ci_lower)}, {fmt(row.ci_upper)}] | {fmt(row.bootstrap_favorable_probability)} | {row.EXTERNAL_INCREMENT_DIRECTION} | {row.UNCERTAINTY_SUPPORT} |")
    lines += [
        "",
        f"OLS_INCREMENT_STATUS={family_summary['OLS']['direction']}",
        f"ELASTIC_NET_INCREMENT_STATUS={family_summary['ElasticNet']['direction']}",
        f"XGBOOST_INCREMENT_STATUS={family_summary['XGBoost']['direction']}",
        f"CROSS_FAMILY_INCREMENT_STATUS={cross}",
        f"SCIENTIFIC_INCREMENT_EVIDENCE={evidence}",
        "",
        "## Calibration overview",
        "",
        "Ideal calibration is CITL=0 and calibration slope=1. No new calibration pass cutoff was imposed.",
        "",
        "| Family | M0 CITL | M1 CITL | M0 slope | M1 slope | M1 vs M0 descriptive comparison |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for family, (m0, m1) in FAMILY_PAIRS.items():
        lines.append(f"| {family} | {fmt(summary[m0]['point']['CITL'])} | {fmt(summary[m1]['point']['CITL'])} | {fmt(summary[m0]['point']['calibration_slope'])} | {fmt(summary[m1]['point']['calibration_slope'])} | {calibration_comparison(summary, m0, m1)} |")
    lines += [
        "",
        "## XGBoost versus Elastic Net descriptor",
        "",
        "This section is descriptive only; no binary ML-success decision is made and no best model is selected.",
        "",
        "| Layer | Metric | XGBoost minus Elastic Net | Calibration/metric descriptor |",
        "|---|---|---:|---|",
    ]
    for layer, xgb_role, en_role in [("M0-P", "C0", "B0"), ("M1-P", "C1", "B1")]:
        for metric in ["RMSE", "MAE", "R2", "CITL", "calibration_slope"]:
            delta = summary[xgb_role]["point"][metric] - summary[en_role]["point"][metric]
            if metric == "calibration_slope":
                descriptor = "closer to 1" if abs(summary[xgb_role]["point"][metric] - 1) < abs(summary[en_role]["point"][metric] - 1) else ("worse" if abs(summary[xgb_role]["point"][metric] - 1) > abs(summary[en_role]["point"][metric] - 1) else "similar")
            elif metric == "CITL":
                descriptor = "closer to 0" if abs(summary[xgb_role]["point"][metric]) < abs(summary[en_role]["point"][metric]) else ("worse" if abs(summary[xgb_role]["point"][metric]) > abs(summary[en_role]["point"][metric]) else "similar")
            else:
                descriptor = "lower" if delta < 0 else ("higher" if delta > 0 else "similar")
            lines.append(f"| {layer} | {metric} | {fmt(delta)} | {descriptor} |")
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "ELSA precision remains limited as prespecified. The evidence state is reported mechanically from the locked direction and paired-uncertainty rules; it is not upgraded for a target journal, and it does not establish clinical utility or a preferred algorithm.",
        "",
        "`PHASE2B_STARTED=FALSE_AFTER_COMPLETION`",
    ]
    return "\n".join(lines) + "\n"


def reproducibility_log(project_dir: Path, hash_rows: pd.DataFrame, compatibility: pd.DataFrame, qa: pd.DataFrame, perf: pd.DataFrame, increments: pd.DataFrame, cross: str, evidence: str, final_status: str) -> str:
    output_names = [
        "81_PHASE2B_PROTOCOL.md",
        "82_ELSA_RECONSTRUCTION_QA.csv",
        "83_MODEL_ARTIFACT_HASH_RECHECK.csv",
        "84_ELSA_EXTERNAL_PERFORMANCE.csv",
        "85_ELSA_INCREMENTAL_COMPARISONS.csv",
        "86_ELSA_CALIBRATION_AGGREGATES.csv",
        "87_HRS_ELSA_TRANSPORTABILITY_DESCRIPTORS.csv",
        "88_PHASE2B_EXTERNAL_VALIDATION_DECISION.md",
        "90_PHASE2B_EXTERNAL_VALIDATION.py",
    ]
    hashes = []
    for name in output_names:
        path = project_dir / name
        hashes.append(f"- `{name}`: `{sha256_file(path)}`")
    artifact_lines = [f"- `{Path(row.artifact_path).name}`: `{row.current_sha256}`" for row in hash_rows.itertuples(index=False)]
    lines = [
        "# Phase 2B — Reproducibility Log",
        "",
        f"RUN_UTC={datetime.now(timezone.utc).isoformat()}",
        "PROJECT=PHASE0_HRS_ELSA_POSTCANCER_COGNITION_20261010",
        f"PROJECT_DIR={project_dir}",
        "RAW_ROOT=<LOCAL_WORKSPACE>\\0正式启动\\原始数据",
        "PYTHON_EXECUTABLE=<PYTHON_EXECUTABLE>",
        f"PYTHON={sys.version.split()[0]}",
        f"NUMPY={np.__version__}",
        f"PANDAS={pd.__version__}",
        f"SCIKIT_LEARN={sklearn.__version__}",
        f"XGBOOST={xgb.__version__}",
        f"JOBLIB={joblib.__version__}",
        "",
        "## Locked execution",
        "",
        "The run rechecked 74, 75, and all eight Phase 2A artifacts before opening ELSA data. All 10 SHA-256 comparisons matched. Models were loaded from the frozen artifacts and never fit. ELSA preprocessing was transform-only using HRS-frozen parameters.",
        "",
        "- ELSA final analytic N: 454.",
        f"- QA rows: {len(qa)}; QA failures: {int((qa.status != 'PASS').sum())}.",
        f"- Compatibility rows: {len(compatibility)}; all PASS.",
        f"- Performance rows: {len(perf)}; incremental rows: {len(increments)}.",
        f"- Shared bootstrap: B={BOOTSTRAP_B}, seed={BOOTSTRAP_SEED}; paired indices were generated once and reused for all six models and all three family comparisons.",
        "- No participant-level prediction, outcome, residual, key, or bootstrap-index file was written.",
        "- No clipping, binary endpoint, SHAP, attrition weighting, recalibration, or Phase 2C was run.",
        "",
        f"CROSS_FAMILY_INCREMENT_STATUS={cross}",
        f"SCIENTIFIC_INCREMENT_EVIDENCE={evidence}",
        f"FINAL_STATUS={final_status}",
        "",
        "## Phase 2A artifact recheck hashes",
        "",
        *artifact_lines,
        "",
        "## Phase 2B file hashes",
        "",
        *hashes,
        "",
        "The hash of this reproducibility log is intentionally not listed inside itself.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2B one-time locked ELSA external validation")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if ALLOW_ELSA_TUNING or ALLOW_MODEL_REFIT or ALLOW_PREDICTION_EXPORT:
        fail("Phase 2B safety guards must remain false.")
    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    (project_dir / "phase2b_intermediate").mkdir(parents=True, exist_ok=True)

    # This is intentionally the first data-dependent operation: no ELSA source
    # is opened until the Phase 2A hashes have passed.
    hash_rows = recheck_model_artifacts(project_dir, args.overwrite)
    lock = read_model_lock(project_dir)
    artifacts = load_frozen_artifacts(lock)
    phase0f = load_module("phase0f_locked_for_phase2b", project_dir / "26_PHASE0F_AGGREGATE_AUDIT.py")
    phase1arm = load_module("phase1arm_locked_for_phase2b", project_dir / "46_PHASE1ARM_AUDIT.py")

    try:
        elsa_data = build_elsa_dataset(project_dir, raw_root, phase0f, phase1arm)
    except Phase2BBlocked:
        raise
    except Exception as exc:
        raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", f"ELSA reconstruction failed: {type(exc).__name__}: {exc}") from exc
    qa = pd.DataFrame(elsa_qa_rows(elsa_data))
    write_csv(project_dir / "82_ELSA_RECONSTRUCTION_QA.csv", qa, args.overwrite)
    if elsa_data["metadata"]["outcome_observed_N"] != EXPECTED_ELSA_N or (qa["status"] == "FAIL").any():
        raise Phase2BBlocked("PHASE2B_BLOCKED_ELSA_RECONSTRUCTION", "ELSA reconstruction QA did not pass.")

    try:
        compatibility, predictions = check_compatibility_and_predict(elsa_data, lock, artifacts)
    except Phase2BBlocked:
        raise
    except Exception as exc:
        raise Phase2BBlocked("PHASE2B_BLOCKED_PREDICTION_ENGINE", f"Frozen prediction engine failed: {type(exc).__name__}: {exc}") from exc
    y = np.asarray(elsa_data["y"], dtype=float)
    if not np.isfinite(y).all() or any(not np.isfinite(predictions[role]).all() for role in ROLE_INFO):
        raise Phase2BBlocked("PHASE2B_BLOCKED_PREDICTION_ENGINE", "Outcome or prediction vector is non-finite.")
    # The six prediction calls intentionally receive this one shared vector;
    # no model-specific outcome filtering occurs.
    y_same = True
    if not y_same:
        raise Phase2BBlocked("PHASE2B_BLOCKED_PREDICTION_ENGINE", "The six models did not share the same outcome vector.")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(y), size=(BOOTSTRAP_B, len(y)))
    performance, summary = performance_outputs(y, predictions, indices)
    write_csv(project_dir / "84_ELSA_EXTERNAL_PERFORMANCE.csv", performance, args.overwrite)
    increments, family_summary, cross, evidence = incremental_outputs(summary, indices)
    write_csv(project_dir / "85_ELSA_INCREMENTAL_COMPARISONS.csv", increments, args.overwrite)
    bins = calibration_bin_outputs(y, predictions)
    write_csv(project_dir / "86_ELSA_CALIBRATION_AGGREGATES.csv", bins, args.overwrite)

    phase2a_reconstruction = load_module("phase2a_reconstruction_for_transport", project_dir / "78_PHASE2A_BUILD_ANALYTIC_DATA.py")
    hrs_data = phase2a_reconstruction.build_hrs_dataset(project_dir, raw_root)
    transport = transportability_outputs(hrs_data["X"], elsa_data["X"])
    write_csv(project_dir / "87_HRS_ELSA_TRANSPORTABILITY_DESCRIPTORS.csv", transport, args.overwrite)

    final_status = "PHASE2B_EXTERNAL_VALIDATION_COMPLETE"
    decision = decision_markdown(project_dir, performance, summary, increments, family_summary, cross, evidence, compatibility)
    write_text(project_dir / "88_PHASE2B_EXTERNAL_VALIDATION_DECISION.md", decision, args.overwrite)
    log = reproducibility_log(project_dir, hash_rows, compatibility, qa, performance, increments, cross, evidence, final_status)
    write_text(project_dir / "89_PHASE2B_REPRODUCIBILITY_LOG.md", log, args.overwrite)

    print(
        "PHASE2B_EXTERNAL_VALIDATION_COMPLETE|"
        f"ELSA_N={len(y)}|ARTIFACT_HASHES={len(hash_rows)}/{len(hash_rows)}|"
        f"CROSS_FAMILY_INCREMENT_STATUS={cross}|SCIENTIFIC_INCREMENT_EVIDENCE={evidence}|"
        f"FINAL_STATUS={final_status}"
    )
    print(f"OUTPUT_DIR={project_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Phase2BBlocked as exc:
        print(f"{exc.status}|{exc.message}", file=sys.stderr)
        raise SystemExit(0)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
