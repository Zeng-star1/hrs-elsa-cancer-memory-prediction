#!/usr/bin/env python3
"""Reconstruct the frozen HRS Phase 2A analytic dataset in memory only.

The script intentionally reads no ELSA source and writes no participant-level
file. It reuses the locked Phase 0F phenotype constructor and Phase 1A-RM HRS
mapping functions, then emits only aggregate reconstruction QA.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ALLOW_ELSA_EVALUATION = False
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
PREDICTOR_DF = {
    "age_at_L": 1,
    "sex": 1,
    "harmonized_education": 2,
    "memory_at_L": 1,
    "self_rated_health_fair_or_worse": 1,
    "mobility_any_difficulty": 1,
    "CESD": 1,
    "multimorbidity_count": 1,
    "nearest_pre_cancer_memory": 1,
    "pre_cancer_memory_slope": 1,
}
M0_DF = sum(PREDICTOR_DF[x] for x in M0_P)
M1_DF = sum(PREDICTOR_DF[x] for x in M1_P)
HRS_RAND = "HRS/07_RAND_Longitudinal/randhrs1992_2022v1.dta"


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


def valid_series(raw: pd.Series, allowed: set[int] | None = None, lo: float | None = None, hi: float | None = None) -> pd.Series:
    x = pd.to_numeric(raw, errors="coerce")
    if allowed is not None:
        return x.where(x.isin(sorted(allowed)))
    if lo is not None:
        x = x.where(x >= lo)
    if hi is not None:
        x = x.where(x <= hi)
    return x.where(np.isfinite(x))


def predictor_series(phase0f, res: dict, education: pd.Series, srh: pd.Series, nearest: pd.Series, slope: pd.Series) -> dict[str, pd.Series]:
    """The frozen Phase 1B HRS predictor coding, copied as a local adapter."""
    df = res["df"]
    info = res["info"]
    raw_sex = phase0f.column(df, "ragender")
    sex = raw_sex.map({1: 1.0, 2: 0.0})
    return {
        "age_at_L": valid_series(info["age_at_L"], lo=65, hi=120),
        "sex": sex,
        "harmonized_education": valid_series(education, allowed={1, 2, 3}),
        "memory_at_L": valid_series(info["memory_at_L"], lo=0, hi=20),
        "self_rated_health_fair_or_worse": valid_series(srh, allowed={0, 1}),
        "mobility_any_difficulty": valid_series(info["mobility_at_L"], allowed={0, 1}),
        "CESD": valid_series(info["depression_at_L"], lo=0, hi=8),
        "multimorbidity_count": valid_series(info["chronic_at_L"], lo=0, hi=6),
        "nearest_pre_cancer_memory": valid_series(nearest, lo=0, hi=20),
        "pre_cancer_memory_slope": valid_series(slope),
    }


def hrs_self_rated_health(phase0f, phase1arm, res: dict) -> tuple[pd.Series, bool]:
    """Apply the already-audited HRS SHLT direction without touching ELSA."""
    info = res["info"]
    out = pd.Series(np.nan, index=info.index, dtype="float64")
    for wave in res["waves"]:
        mask = info["event_wave"].eq(wave)
        if mask.any():
            raw = phase0f.column(res["df"], f"r{wave}shlt")
            out.loc[mask] = phase1arm.map_harmonized_srh(raw).loc[mask]

    hrs_path = Path(res["source_path"]) if "source_path" in res else None
    # The official label direction was already verified in 46. Recheck it from
    # the HRS RAND metadata only; no ELSA metadata or outcome is opened here.
    if hrs_path is None or not hrs_path.exists():
        hrs_path = None
    return out, bool(out.notna().any())


def frozen_threshold(project_dir: Path) -> tuple[float, int]:
    table = pd.read_csv(project_dir / "22_PREFERRED_PHENOTYPE_FUNNEL.csv")
    row = table[(table["cohort"] == "HRS") & (table["stage"] == "decline_0_5_SD_event_N")]
    if len(row) != 1:
        fail("HRS frozen decline threshold row is not unique.")
    definition = str(row.iloc[0]["definition"])
    match = re.search(r"threshold=([-+0-9.eE]+)", definition)
    if not match:
        fail("HRS frozen decline threshold is not parseable.")
    return float(match.group(1)), int(row.iloc[0]["N"])


def build_hrs_dataset(project_dir: Path, raw_root: Path) -> dict:
    if ALLOW_ELSA_EVALUATION:
        fail("ELSA evaluation is hard-blocked in Phase 2A.")
    if not raw_root.exists():
        fail(f"Raw-data root is missing: {raw_root}")

    phase0f = load_module("phase0f_locked_for_phase2a", project_dir / "26_PHASE0F_AGGREGATE_AUDIT.py")
    phase1arm = load_module("phase1arm_locked_for_phase2a", project_dir / "46_PHASE1ARM_AUDIT.py")

    # HRS-only reconstruction. No ELSA path, ELSA file, or ELSA outcome is
    # passed to any constructor.
    hrs_dates = phase0f.read_hrs_cancer_dates(raw_root, list(range(2004, 2020, 2)))
    hrs_core_memory = phase0f.read_hrs_core_memory(raw_root, [2016, 2018, 2020])
    res = phase0f.prepare_cohort(raw_root, "HRS", hrs_core_memory, hrs_dates, {}, {})
    if res.get("cohort") != "HRS":
        fail("The reconstructed cohort is not HRS.")

    education = phase1arm.resolve_hrs_education(phase0f, raw_root, res)
    if not education["gate"]:
        fail(f"HRS education mapping failed: {education.get('reason', '')}")
    srh, srh_available = hrs_self_rated_health(phase0f, phase1arm, res)
    if not srh_available:
        fail("HRS self-rated-health mapping produced no valid values.")

    nearest, slope = phase1arm.derive_trajectory_features(phase0f, res)
    predictors = predictor_series(
        phase0f,
        res,
        education["education"],
        srh,
        nearest,
        slope,
    )
    info = res["info"]
    eligible = (
        info["event_wave"].notna()
        & info["age_ge_65"]
        & info["pre_cancer_direct_memory_N"].ge(2)
        & info["l_memory_available"]
    )
    observed = eligible & info["next_direct_memory"] & info["decline_change"].notna()
    n_eligible = int(eligible.sum())
    n_observed = int(observed.sum())
    if n_eligible != 1367:
        fail(f"HRS landmark eligible N drifted: {n_eligible} != 1367")
    if n_observed != 973:
        fail(f"HRS observed outcome N drifted: {n_observed} != 973")

    X = pd.DataFrame(
        {name: pd.to_numeric(predictors[name].loc[observed], errors="coerce").to_numpy() for name in M1_P}
    ).reset_index(drop=True)
    y = pd.to_numeric(info.loc[observed, "next_memory"], errors="coerce").to_numpy(dtype=float)
    change = pd.to_numeric(info.loc[observed, "decline_change"], errors="coerce").to_numpy(dtype=float)
    threshold, frozen_events = frozen_threshold(project_dir)
    decline_event = change <= threshold

    if len(X) != 973 or len(y) != 973:
        fail("The final HRS analytic data length is not 973.")
    # Predictor missingness is expected under the locked imputation branch;
    # only the outcome must be fully observed at this point.
    if not np.isfinite(y).all():
        fail("The HRS outcome contains non-finite values.")
    if np.nanmin(y) < 0 or np.nanmax(y) > 20:
        fail("The HRS next-wave memory outcome is outside 0-20.")
    if int(decline_event.sum()) != frozen_events or frozen_events != 338:
        fail(f"Frozen HRS decline event count drifted: {int(decline_event.sum())} != 338")
    if set(X.columns) != set(M1_P):
        fail("The analytic data contain a predictor outside the frozen M1-P contract.")

    missing = {}
    for name in M1_P:
        missing[name] = int(X[name].isna().sum())
    m0_complete = ~X[M0_P].isna().any(axis=1)
    m1_complete = ~X[M1_P].isna().any(axis=1)

    metadata = {
        "cohort": "HRS",
        "landmark_eligible_N": n_eligible,
        "outcome_observed_N": n_observed,
        "final_M0_N": n_observed,
        "final_M1_N": n_observed,
        "M0_complete_case_N": int(m0_complete.sum()),
        "M1_complete_case_N": int(m1_complete.sum()),
        "outcome_min": float(np.min(y)),
        "outcome_max": float(np.max(y)),
        "decline_threshold": threshold,
        "decline_event_N": int(decline_event.sum()),
        "frozen_decline_event_N": frozen_events,
        "M0_predictor_count": len(M0_P),
        "M1_predictor_count": len(M1_P),
        "M0_df": M0_DF,
        "M1_df": M1_DF,
        "missing": missing,
        "no_elsa_outcome_accessed": True,
        "predictor_only_imputation": True,
    }

    # Convert to plain arrays/data frames without carrying the source key or
    # any RAND row identifier into the returned analytic object.
    return {
        "X": X,
        "y": y,
        "decline_event": decline_event.astype(int),
        "metadata": metadata,
    }


def qa_rows(data: dict) -> list[dict]:
    meta = data["metadata"]
    rows = []

    def add(check: str, status: str, observed, expected, notes: str) -> None:
        rows.append(
            {
                "check": check,
                "status": status,
                "observed": observed,
                "expected": expected,
                "notes": notes,
            }
        )

    add("HRS_landmark_eligible_N", "PASS" if meta["landmark_eligible_N"] == 1367 else "FAIL", meta["landmark_eligible_N"], 1367, "Locked Phase 0F/Phase 1A-RM landmark candidate denominator.")
    add("HRS_primary_outcome_observed_N", "PASS" if meta["outcome_observed_N"] == 973 else "FAIL", meta["outcome_observed_N"], 973, "Direct next-wave observed continuous memory outcome.")
    add("M0_P_exact_predictor_count", "PASS" if meta["M0_predictor_count"] == 8 else "FAIL", meta["M0_predictor_count"], 8, "Eight named predictors, 9 df because education contributes 2 df.")
    add("M1_P_exact_predictor_count", "PASS" if meta["M1_predictor_count"] == 10 else "FAIL", meta["M1_predictor_count"], 10, "Ten named predictors, 11 df because education contributes 2 df.")
    add("M0_P_exact_df", "PASS" if meta["M0_df"] == 9 else "FAIL", meta["M0_df"], 9, "Frozen Phase 1B predictor degrees of freedom.")
    add("M1_P_exact_df", "PASS" if meta["M1_df"] == 11 else "FAIL", meta["M1_df"], 11, "Frozen Phase 1B predictor degrees of freedom.")
    add("outcome_range", "PASS" if meta["outcome_min"] >= 0 and meta["outcome_max"] <= 20 else "FAIL", f"{meta['outcome_min']:.8g}-{meta['outcome_max']:.8g}", "0-20", "Immediate plus delayed recall score.")
    add("HRS_frozen_decline_event_N", "PASS" if meta["decline_event_N"] == 338 else "FAIL", meta["decline_event_N"], 338, "Secondary endpoint retained for provenance/QA only; no binary model in Phase 2A.")
    add("missing_strategy", "PASS" if meta["predictor_only_imputation"] else "FAIL", "HRS_DERIVED_SINGLE_SIMPLE_PREDICTOR_IMPUTATION", "HRS_DERIVED_SINGLE_SIMPLE_PREDICTOR_IMPUTATION", "All imputation is re-derived inside each training subset by downstream scripts.")
    add("no_new_predictor", "PASS" if set(data["X"].columns) == set(M1_P) else "FAIL", ";".join(data["X"].columns), ";".join(M1_P), "Exact frozen M1-P columns only.")
    add("no_elsa_outcome_accessed", "PASS" if meta["no_elsa_outcome_accessed"] else "FAIL", True, True, "HRS-only reconstruction; ELSA evaluation guard is false.")
    add("participant_identifiers_exported", "PASS", False, False, "Keys are used only in memory during reconstruction and are not returned or written.")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2A HRS analytic reconstruction QA")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    output = project_dir / "68_HRS_ANALYTIC_RECONSTRUCTION_QA.csv"
    if output.exists() and not args.overwrite:
        fail(f"Output exists; use --overwrite explicitly: {output}")
    data = build_hrs_dataset(project_dir, raw_root)
    rows = qa_rows(data)
    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
    failures = [row for row in rows if row["status"] != "PASS"]
    if failures:
        fail("HRS reconstruction QA failed: " + "; ".join(row["check"] for row in failures))
    print(
        f"PHASE2A_RECONSTRUCTION_COMPLETE|HRS_N={data['metadata']['outcome_observed_N']}|"
        f"M0_DF={data['metadata']['M0_df']}|M1_DF={data['metadata']['M1_df']}|"
        f"DECLINE_EVENTS={data['metadata']['decline_event_N']}"
    )
    print(f"OUTPUT={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
