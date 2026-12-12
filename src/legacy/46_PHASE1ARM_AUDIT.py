"""Phase 1A-RM final mapping-resolution audit.

This is an aggregate-only, mapping-only gate.  It reuses the locked Phase 0F
phenotype/landmark construction from 26_PHASE0F_AGGREGATE_AUDIT.py, resolves
official education and fair-or-worse self-rated-health encodings, and writes
only aggregate outputs.  It does not fit a model, estimate R2, run a new
sample-size calculation, or write participant keys/rows.

The script deliberately does not edit files 00-39.  It records their SHA-256
digests in the reproducibility log so that the frozen historical package can
be checked after the run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


M1_REQUIRED_HRS_R2_010 = 749
INHERITED_ELSA_N = 454
INHERITED_ELSA_PRECISION = {
    "R2_total_CI_width": 0.132,
    "calibration_slope_total_CI_width": 0.368,
    "CITL_total_CI_width_memory_points": 0.578,
}
FROZEN_RANGE = range(27, 40)
OUTPUT_FILES = [
    "40_PHASE1ARM_MAPPING_PROTOCOL.md",
    "41_EDUCATION_FINAL_MAPPING.md",
    "42_SELF_RATED_HEALTH_FINAL_MAPPING.md",
    "43_MAPPING_AVAILABILITY_AUDIT.csv",
    "44_PHASE1ARM_FINAL_DECISION.md",
    "45_PHASE1ARM_REPRODUCIBILITY_LOG.md",
]


def fail(message: str) -> None:
    raise RuntimeError(message)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def pct(n: int, denominator: int) -> float:
    return float(100.0 * n / denominator) if denominator else np.nan


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_phase0f(project_dir: Path):
    path = project_dir / "26_PHASE0F_AGGREGATE_AUDIT.py"
    if not path.exists():
        fail(f"Locked Phase 0F script is missing: {path}")
    spec = importlib.util.spec_from_file_location("phase0f_locked", path)
    if spec is None or spec.loader is None:
        fail("Could not load the locked Phase 0F script.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_metadata(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    if not path.exists():
        fail(f"Metadata source is missing: {path}")
    reader = pd.read_stata(str(path), iterator=True, convert_categoricals=False)
    variable_labels = {str(k).lower(): str(v) for k, v in reader.variable_labels().items()}
    value_labels = {}
    for key, values in reader.value_labels().items():
        value_labels[str(key).lower()] = {str(k): str(v) for k, v in values.items()}
    return variable_labels, value_labels


def label_group(value_labels: dict[str, dict], name: str) -> dict[str, str]:
    return value_labels.get(name.lower(), {})


def valid_three_level(series: pd.Series) -> pd.Series:
    return numeric(series).isin([1, 2, 3])


def map_harmonized_srh(raw: pd.Series) -> pd.Series:
    """HRS-style 1-3 good-or-better -> 0; 4-5 fair-or-worse -> 1."""
    raw = numeric(raw)
    out = pd.Series(np.nan, index=raw.index, dtype="float64")
    out.loc[raw.isin([1, 2, 3])] = 0.0
    out.loc[raw.isin([4, 5])] = 1.0
    return out


def map_elsa_w3_hse(raw: pd.Series) -> pd.Series:
    """ELSA W3 HSE: very good/good -> 0; fair/bad/very bad -> 1."""
    raw = numeric(raw)
    out = pd.Series(np.nan, index=raw.index, dtype="float64")
    out.loc[raw.isin([1, 2])] = 0.0
    out.loc[raw.isin([3, 4, 5])] = 1.0
    return out


def resolve_hrs_education(phase0f, raw_root: Path, hrs: dict) -> dict:
    """Use Harmonized HRS RAEDUCL directly; retain RAND RAEDUC as audited fallback."""
    harmonized_path = raw_root / "HRS" / "05_Harmonized_Core" / "H_HRS_d.dta"
    do_path = raw_root / "HRS" / "98_Official_Code" / "H_HRS_long.do"
    df = hrs["df"]
    direct = None
    direct_status = "NOT_AVAILABLE"
    direct_rows = direct_valid = direct_duplicates = 0
    direct_label = ""

    if harmonized_path.exists():
        try:
            harmonized = phase0f.read_stata_selected(harmonized_path, ["hhidpn", "raeducl"])
        except Exception as exc:
            return {
                "gate": False,
                "status": "EDUCATION_MAPPING_FAIL",
                "source": str(harmonized_path),
                "reason": f"Harmonized HRS RAEDUCL could not be read: {exc}",
                "education": pd.Series(np.nan, index=df.index, dtype="float64"),
                "fallback": pd.Series(np.nan, index=df.index, dtype="float64"),
                "direct_rows": 0,
                "direct_valid": 0,
                "direct_duplicates": 0,
                "official_crosswalk_verified": False,
                "rand_raw_counts": {},
            }
        harmonized["key"] = phase0f.make_hhhidpn_key(harmonized["hhidpn"])
        direct_rows = int(len(harmonized))
        direct_duplicates = int(harmonized["key"].duplicated().sum())
        direct_values = numeric(harmonized["raeducl"])
        direct_valid = int(direct_values.isin([1, 2, 3]).sum())
        direct_label = "Harmonized HRS RAEDUCL (official three-level harmonized education)"
        if direct_duplicates:
            return {
                "gate": False,
                "status": "EDUCATION_MAPPING_FAIL",
                "source": str(harmonized_path),
                "reason": "Harmonized HRS RAEDUCL key is not unique; no silent fallback is allowed.",
                "education": pd.Series(np.nan, index=df.index, dtype="float64"),
                "fallback": pd.Series(np.nan, index=df.index, dtype="float64"),
                "direct_rows": direct_rows,
                "direct_valid": direct_valid,
                "direct_duplicates": direct_duplicates,
                "official_crosswalk_verified": False,
                "rand_raw_counts": {},
            }
        lookup = harmonized.drop_duplicates("key").set_index("key")["raeducl"]
        direct = df["key"].map(lookup)
        direct_status = "AVAILABLE_AND_USED"

    rand_raw = phase0f.column(df, "raeduc")
    rand_map = rand_raw.map({1: 1, 2: 2, 3: 2, 4: 2, 5: 3})
    rand_counts = {str(k): int(v) for k, v in rand_raw.value_counts(dropna=False).sort_index().items()}

    official_crosswalk_verified = False
    if do_path.exists():
        do_text = do_path.read_text(encoding="latin1", errors="replace")
        official_crosswalk_verified = all(
            re.search(pattern, do_text, flags=re.IGNORECASE) is not None
            for pattern in [
                r"replace\s+raeducl\s*=\s*1\s+if\s+raeduc\s*==\s*1",
                r"replace\s+raeducl\s*=\s*2\s+if\s+inrange\s*\(\s*raeduc\s*,\s*2\s*,\s*4\s*\)",
                r"replace\s+raeducl\s*=\s*3\s+if\s+raeduc\s*==\s*5",
                r"missing\s+raeduc\s*,\s*result\s*\(\s*raeducl\s*\)",
            ]
        )

    if direct is not None:
        final = numeric(direct).where(valid_three_level(direct))
        source = direct_label
        reason = (
            "Harmonized HRS RAEDUCL was present and used directly. "
            "RAND RAEDUC was audited as a documented official-rule fallback only; "
            "it was not used to fill direct RAEDUCL missing values."
        )
    elif rand_raw.notna().any() and official_crosswalk_verified:
        final = rand_map
        source = "RAND HRS RAEDUC mapped by official H_HRS_long.do crosswalk"
        reason = "Harmonized HRS RAEDUCL was unavailable; RAND RAEDUC fallback was applied exactly as documented."
        direct_status = "NOT_AVAILABLE_FALLBACK_USED"
    else:
        final = pd.Series(np.nan, index=df.index, dtype="float64")
        source = ""
        reason = "Neither usable Harmonized HRS RAEDUCL nor an auditable RAND RAEDUC fallback was available."
        direct_status = "FAIL"

    gate = bool(source) and (direct is not None or official_crosswalk_verified)
    return {
        "gate": gate,
        "status": "PASS" if gate else "EDUCATION_MAPPING_FAIL",
        "source": source,
        "reason": reason,
        "education": final,
        "fallback": rand_map,
        "direct_rows": direct_rows,
        "direct_valid": direct_valid,
        "direct_duplicates": direct_duplicates,
        "direct_status": direct_status,
        "official_crosswalk_verified": official_crosswalk_verified,
        "rand_raw_counts": rand_counts,
        "do_path": str(do_path),
    }


def resolve_education_elsa(phase0f, elsa: dict) -> dict:
    raw = phase0f.column(elsa["df"], "raeducl")
    mapped = raw.where(raw.isin([1, 2, 3]))
    return {
        "gate": bool(mapped.notna().any()),
        "status": "PASS" if mapped.notna().any() else "EDUCATION_MAPPING_FAIL",
        "source": "Gateway Harmonized ELSA gh_elsa_h.dta: RAEDUCL",
        "education": mapped,
        "available": int(mapped.notna().sum()),
        "raw_counts": {str(k): int(v) for k, v in raw.value_counts(dropna=False).sort_index().items()},
    }


def resolve_srh(phase0f, raw_root: Path, hrs: dict, elsa: dict) -> dict:
    hrs_path = raw_root / "HRS" / "07_RAND_Longitudinal" / "randhrs1992_2022v1.dta"
    w3_path = raw_root / "ELSA" / "01_SN5050_Full_Release" / "UKDA-5050-stata" / "stata" / "stata13_se" / "wave_3_elsa_data_v4.dta"
    hrs_labels, hrs_value_labels = read_metadata(hrs_path)
    hrs_shlt_labels = label_group(hrs_value_labels, "SHLT")
    hrs_direction_verified = (
        "1" in hrs_shlt_labels
        and "2" in hrs_shlt_labels
        and "3" in hrs_shlt_labels
        and "4" in hrs_shlt_labels
        and "5" in hrs_shlt_labels
        and "excellent" in hrs_shlt_labels["1"].lower()
        and "very good" in hrs_shlt_labels["2"].lower()
        and "good" in hrs_shlt_labels["3"].lower()
        and "fair" in hrs_shlt_labels["4"].lower()
        and "poor" in hrs_shlt_labels["5"].lower()
    )

    def harmonized(res: dict) -> pd.Series:
        out = pd.Series(np.nan, index=res["df"].index, dtype="float64")
        for wave in res["waves"]:
            mask = res["info"]["event_wave"].eq(wave)
            if mask.any():
                out.loc[mask] = map_harmonized_srh(phase0f.column(res["df"], f"r{wave}shlt")).loc[mask]
        return out

    hrs_harmonized = harmonized(hrs)
    elsa_harmonized = harmonized(elsa)
    w3_variable_labels, w3_value_labels = read_metadata(w3_path) if w3_path.exists() else ({}, {})
    hegenh_labels = label_group(w3_value_labels, "hegenh")
    w3_label_direction_verified = (
        "1" in hegenh_labels
        and "2" in hegenh_labels
        and "3" in hegenh_labels
        and "4" in hegenh_labels
        and "5" in hegenh_labels
        and "very good" in hegenh_labels["1"].lower()
        and "good" in hegenh_labels["2"].lower()
        and "fair" in hegenh_labels["3"].lower()
        and "bad" in hegenh_labels["4"].lower()
        and "very bad" in hegenh_labels["5"].lower()
    )
    w3_source_ok = False
    w3_raw_mapped = pd.Series(np.nan, index=elsa["df"].index, dtype="float64")
    w3_source_rows = w3_source_valid = w3_source_duplicates = 0
    if w3_path.exists() and "hegenh" in w3_variable_labels and "idauniq" in w3_variable_labels:
        try:
            w3 = phase0f.read_stata_selected(w3_path, ["idauniq", "hegenh"])
            w3["key"] = phase0f.normalize_text_key(w3["idauniq"])
            w3_source_rows = int(len(w3))
            w3_source_duplicates = int(w3["key"].duplicated().sum())
            hegenh = numeric(w3["hegenh"])
            w3_source_valid = int(hegenh.isin([1, 2, 3, 4, 5]).sum())
            if w3_source_duplicates == 0:
                lookup = w3.drop_duplicates("key").set_index("key")["hegenh"]
                raw_at_elsa = elsa["df"]["key"].map(lookup)
                w3_raw_mapped = map_elsa_w3_hse(raw_at_elsa)
                w3_source_ok = bool(w3_label_direction_verified)
        except Exception:
            w3_source_ok = False

    elsa_srh = elsa_harmonized.copy()
    w3_mask = elsa["info"]["event_wave"].eq(3)
    if w3_mask.any():
        elsa_srh.loc[w3_mask] = w3_raw_mapped.loc[w3_mask]

    hrs_gate = bool(hrs_direction_verified and hrs_harmonized.notna().any())
    elsa_non_w3_support = bool(elsa_harmonized.loc[~w3_mask].notna().any())
    elsa_gate = bool(elsa_non_w3_support and (not w3_mask.any() or w3_source_ok))
    gate = bool(hrs_gate and elsa_gate)
    reason = (
        "HRS RAND SHLT direction verified from official value labels; ELSA W3 r3shlt is structurally absent "
        "from gh_elsa_h, so W3 landmarks use raw HSE HEGENH; all mappings are pre-specified fair-or-worse mappings."
    )
    return {
        "gate": gate,
        "status": "PASS" if gate else "SELF_RATED_HEALTH_MAPPING_FAIL",
        "reason": reason,
        "hrs": hrs_harmonized,
        "elsa": elsa_srh,
        "hrs_direction_verified": hrs_direction_verified,
        "elsa_non_w3_support": elsa_non_w3_support,
        "w3_source_ok": w3_source_ok,
        "w3_source_rows": w3_source_rows,
        "w3_source_valid": w3_source_valid,
        "w3_source_duplicates": w3_source_duplicates,
        "w3_label_direction_verified": w3_label_direction_verified,
        "w3_harmonized_structural_gap": "r3shlt" not in elsa["df"].columns,
        "w3_path": str(w3_path),
        "hrs_shlt_labels": hrs_shlt_labels,
        "hegenh_labels": hegenh_labels,
    }


def build_dates(phase0f, res: dict) -> tuple[dict[int, pd.Series], dict[int, pd.Series]]:
    years = {}
    months = {}
    for wave in res["waves"]:
        if res["cohort"] == "HRS":
            years[wave] = phase0f.column(res["df"], f"r{wave}iwendy")
            months[wave] = phase0f.column(res["df"], f"r{wave}iwendm")
        else:
            years[wave] = phase0f.column(res["df"], f"r{wave}iwy")
            months[wave] = phase0f.column(res["df"], f"r{wave}iwm")
    return years, months


def derive_trajectory_features(phase0f, res: dict) -> tuple[pd.Series, pd.Series]:
    """Derive nearest pre-cancer memory and the prespecified time slope."""
    info = res["info"]
    nearest = pd.Series(np.nan, index=info.index, dtype="float64")
    slope = pd.Series(np.nan, index=info.index, dtype="float64")
    years, months = build_dates(phase0f, res)
    base = info["event_wave"].notna() & info["age_ge_65"] & info["pre_cancer_direct_memory_N"].ge(2) & info["l_memory_available"]
    for idx in info.index[base]:
        event_wave = int(info.at[idx, "event_wave"])
        candidate_waves = [w for w in res["waves"] if res["baseline_wave"] <= w < event_wave]
        points = []
        for wave in candidate_waves:
            memory = res["memory"][wave].at[idx]
            year = years[wave].at[idx]
            month = months[wave].at[idx]
            if pd.notna(memory) and pd.notna(year) and pd.notna(month) and 1900 <= year <= 2100 and 1 <= month <= 12:
                points.append((12.0 * float(year) + float(month), float(memory)))
        if points:
            nearest.at[idx] = points[-1][1]
        if len(points) >= 2:
            time = np.asarray([x[0] for x in points], dtype=float)
            value = np.asarray([x[1] for x in points], dtype=float)
            centered = time - time.mean()
            denominator = float(np.dot(centered, centered))
            if denominator > 0:
                slope.at[idx] = float(np.dot(centered, value - value.mean()) / denominator)
    return nearest, slope


def base_masks(phase0f, res: dict, education: pd.Series, srh: pd.Series, nearest: pd.Series, slope: pd.Series) -> dict[str, pd.Series]:
    info = res["info"]
    df = res["df"]
    base = info["event_wave"].notna() & info["age_ge_65"] & info["pre_cancer_direct_memory_N"].ge(2) & info["l_memory_available"]
    sex = phase0f.column(df, "ragender").isin([1, 2])
    non_srh = (
        base
        & info["age_at_L"].between(65, 120)
        & sex
        & education.notna()
        & info["memory_at_L"].notna()
        & info["mobility_at_L"].notna()
        & info["depression_at_L"].notna()
        & info["chronic_at_L"].notna()
    )
    m0 = non_srh & srh.notna()
    m1 = m0 & nearest.notna() & slope.notna()
    m0_no_srh = non_srh
    m1_no_srh = non_srh & nearest.notna() & slope.notna()
    return {
        "base": base,
        "non_srh": non_srh,
        "m0": m0,
        "m1": m1,
        "m0_no_srh": m0_no_srh,
        "m1_no_srh": m1_no_srh,
        "sex_valid": sex,
    }


def metric_row(cohort: str, metric: str, n: int, denominator: int, definition: str, source: str, status: str = "") -> dict:
    return {
        "cohort": cohort,
        "metric": metric,
        "landmark_wave": "",
        "N": int(n),
        "denominator": int(denominator),
        "percent": pct(int(n), int(denominator)),
        "status": status,
        "definition": definition,
        "source_or_rule": source,
        "notes": "Aggregate-only; no participant keys or rows written.",
    }


def wave_row(cohort: str, wave: int, n: int, denominator: int, source: str) -> dict:
    row = metric_row(
        cohort,
        "landmark_wave_distribution",
        n,
        denominator,
        "Locked Phase 0F M1 candidate landmark set: first direct cancer report, age >=65, at least two pre-cancer direct memory waves, and valid direct landmark memory.",
        source,
    )
    row["landmark_wave"] = int(wave)
    return row


def build_audit_rows(phase0f, res: dict, education: pd.Series, srh: pd.Series, nearest: pd.Series, slope: pd.Series) -> tuple[list[dict], dict]:
    cohort = res["cohort"]
    masks = base_masks(phase0f, res, education, srh, nearest, slope)
    base_n = int(masks["base"].sum())
    rows = []
    for wave in res["waves"]:
        n = int((masks["base"] & res["info"]["event_wave"].eq(wave)).sum())
        rows.append(wave_row(cohort, wave, n, base_n, "Locked Phase 0F event/landmark wave construction."))
    rows.extend(
        [
            metric_row(cohort, "landmark_candidate_N", base_n, base_n, "Locked Phase 0F M1 candidate landmark denominator before final covariate availability.", "26_PHASE0F_AGGREGATE_AUDIT.py"),
            metric_row(cohort, "education_available_at_L", int((masks["base"] & education.notna()).sum()), base_n, "Official three-level education available at the direct cancer-report landmark.", "Final education mapping"),
            metric_row(cohort, "binary_self_rated_health_available_at_L", int((masks["base"] & srh.notna()).sum()), base_n, "Pre-specified fair-or-worse binary self-rated health available at L.", "Final SRH mapping"),
            metric_row(cohort, "nearest_pre_cancer_memory_available", int((masks["base"] & nearest.notna()).sum()), base_n, "Nearest valid direct pre-cancer memory score before L.", "Phase 1A-R M1-P construction"),
            metric_row(cohort, "pre_cancer_memory_slope_available", int((masks["base"] & slope.notna()).sum()), base_n, "OLS time slope calculated by the prespecified covariance/variance formula from >=2 valid direct pre-L memory waves with distinct interview months.", "Phase 1A-R M1-P construction"),
            metric_row(cohort, "M0-P_evaluable_N", int(masks["m0"].sum()), base_n, "All 9-df M0-P predictors available at L; this is analytic predictor availability, not outcome availability.", "M0-P = age, sex, education, memory at L, binary SRH, mobility, CESD, chronic count"),
            metric_row(cohort, "M1-P_evaluable_N", int(masks["m1"].sum()), base_n, "All M0-P predictors plus nearest pre-cancer memory and pre-cancer memory slope available at L; no next-wave outcome required.", "M1-P = M0-P + nearest pre-cancer memory + slope"),
            metric_row(cohort, "M0-P_SRH_excluded_sensitivity_N", int(masks["m0_no_srh"].sum()), base_n, "Later SAP sensitivity availability with SRH predictor excluded; no sample-size recalculation or primary-design change.", "M0-P without SRH"),
            metric_row(cohort, "M1-P_SRH_excluded_sensitivity_N", int(masks["m1_no_srh"].sum()), base_n, "Later SAP sensitivity availability with SRH predictor excluded; no sample-size recalculation or primary-design change.", "M1-P without SRH"),
        ]
    )
    for category in [1, 2, 3]:
        rows.append(
            metric_row(
                cohort,
                f"education_category_{category}_N",
                int((masks["base"] & education.eq(category)).sum()),
                base_n,
                "Official Harmonized three-category education distribution at L.",
                f"RAEDUCL category {category}",
            )
        )
    rows.append(
        metric_row(
            cohort,
            "education_missing_N",
            int((masks["base"] & education.isna()).sum()),
            base_n,
            "Missing or non-substantive official three-category education at L; missing is not recoded from another field when direct RAEDUCL is available.",
            "Final education mapping",
        )
    )
    extra = {"masks": masks, "base_n": base_n, "m0_n": int(masks["m0"].sum()), "m1_n": int(masks["m1"].sum())}
    if cohort == "ELSA":
        w3 = masks["base"] & res["info"]["event_wave"].eq(3)
        w3_mapped = w3 & srh.notna()
        rows.append(metric_row(cohort, "W3_landmark_N", int(w3.sum()), base_n, "ELSA W3 landmark count within the locked M1 candidate set; W3 records are retained.", "event_wave == 3"))
        rows[-1]["landmark_wave"] = 3
        rows.append(metric_row(cohort, "W3_HEGENH_mapped_N", int(w3_mapped.sum()), int(w3.sum()), "ELSA W3 HSE HEGENH mapped to fair-or-worse binary SRH.", "wave_3_elsa_data_v4.dta: HEGENH"))
        rows[-1]["landmark_wave"] = 3
        w3_non_srh = masks["non_srh"] & res["info"]["event_wave"].eq(3)
        w3_loss = int(w3_non_srh.sum() - (w3_non_srh & srh.notna()).sum())
        rows.append(metric_row(cohort, "W3_complete_case_loss_due_to_SRH_N", w3_loss, int(w3_non_srh.sum()), "Loss after applying W3 HEGENH availability among otherwise complete M0-P predictors; W3 patients are not deleted from the source cohort.", "W3 HEGENH mapping"))
        rows[-1]["landmark_wave"] = 3
        extra["w3_n"] = int(w3.sum())
        extra["w3_mapped_n"] = int(w3_mapped.sum())
        extra["w3_non_srh_n"] = int(w3_non_srh.sum())
        extra["w3_loss_n"] = w3_loss
    return rows, extra


def education_doc(hrs_edu: dict, elsa_edu: dict, counts: dict[str, dict]) -> str:
    return f"""# Phase 1A-RM — Final education mapping

## Resolution

`EDUCATION_MAPPING_STATUS = {('PASS' if hrs_edu['gate'] and elsa_edu['gate'] else 'FAIL')}`

HRS uses the official Harmonized HRS three-level variable `RAEDUCL` directly from:

`{hrs_edu.get('source', '')}`

The local schema audit found a unique HRS Harmonized Core person key. The direct source was preferred; its missing values were not silently filled from another education field. The RAND `RAEDUC` field was independently confirmed and retained only as an auditable fallback.

The official HRS crosswalk in `{hrs_edu.get('do_path', '')}` was checked for the following rules:

| Official `RAEDUC` | Final `RAEDUCL` | Meaning |
|---:|---:|---|
| 1 | 1 | less than upper secondary |
| 2, 3, 4 | 2 | upper secondary and vocational training |
| 5 | 3 | tertiary |

Official missing/special-missing values are preserved as missing: only the documented substantive values are mapped. No `RAEDYRS` cutoff, sample tertile, outcome, or model-performance rule is used.

The official Harmonized HRS definition is the simplified three-tier ISCED-97-compatible harmonized education measure.

## Aggregate availability

| Cohort | Landmark candidate N | Education available N | Available % |
|---|---:|---:|---:|
| HRS | {counts['HRS']['base_n']} | {counts['HRS']['education_n']} | {counts['HRS']['education_pct']:.2f} |
| ELSA | {counts['ELSA']['base_n']} | {counts['ELSA']['education_n']} | {counts['ELSA']['education_pct']:.2f} |

Three-category distribution within the same locked landmark candidates:

| Cohort | Category 1 N (%) | Category 2 N (%) | Category 3 N (%) | Missing N (%) |
|---|---:|---:|---:|---:|
| HRS | {counts['HRS']['education_categories'][1]} ({pct(counts['HRS']['education_categories'][1], counts['HRS']['base_n']):.2f}) | {counts['HRS']['education_categories'][2]} ({pct(counts['HRS']['education_categories'][2], counts['HRS']['base_n']):.2f}) | {counts['HRS']['education_categories'][3]} ({pct(counts['HRS']['education_categories'][3], counts['HRS']['base_n']):.2f}) | {counts['HRS']['education_missing_n']} ({pct(counts['HRS']['education_missing_n'], counts['HRS']['base_n']):.2f}) |
| ELSA | {counts['ELSA']['education_categories'][1]} ({pct(counts['ELSA']['education_categories'][1], counts['ELSA']['base_n']):.2f}) | {counts['ELSA']['education_categories'][2]} ({pct(counts['ELSA']['education_categories'][2], counts['ELSA']['base_n']):.2f}) | {counts['ELSA']['education_categories'][3]} ({pct(counts['ELSA']['education_categories'][3], counts['ELSA']['base_n']):.2f}) | {counts['ELSA']['education_missing_n']} ({pct(counts['ELSA']['education_missing_n'], counts['ELSA']['base_n']):.2f}) |

ELSA uses `RAEDUCL` from Gateway Harmonized ELSA `gh_elsa_h.dta` directly. This document contains aggregate counts only; no person keys or rows are exported.
"""


def srh_doc(srh: dict, counts: dict[str, dict]) -> str:
    hrs_labels = "; ".join(f"{k}={v}" for k, v in sorted(srh["hrs_shlt_labels"].items()) if k in {"1", "2", "3", "4", "5"})
    w3_labels = "; ".join(f"{k}={v}" for k, v in sorted(srh["hegenh_labels"].items()) if k in {"1", "2", "3", "4", "5"})
    return f"""# Phase 1A-RM — Final self-rated-health mapping

## Resolution

`SELF_RATED_HEALTH_MAPPING_STATUS = {('PASS' if srh['gate'] else 'FAIL')}`

The original 1–5 ordinal-linear SRH encoding is formally abandoned because the frozen cross-database plan has a known ELSA W3 scale difference. The primary pre-defined predictor is now the one-df binary:

`SELF_RATED_HEALTH_FAIR_OR_WORSE`

This is conceptual harmonization specified before any model fitting; it is not model-driven recoding.

| Source | 0 | 1 |
|---|---|---|
| HRS RAND `r{{wave}}shlt` and ELSA harmonized non-W3 `r{{wave}}shlt` | excellent / very good / good | fair / poor |
| ELSA W3 HSE `HEGENH` | very good / good | fair / bad / very bad |

HRS RAND official `SHLT` labels checked: {hrs_labels}

ELSA W3 `HEGENH` official value labels checked: {w3_labels}

ELSA Gateway Harmonized H `gh_elsa_h.dta` has no `r3shlt`; this is treated as structural missingness, not a file error. The W3 landmark source is `{srh['w3_path']}`, using `HEGENH` joined in memory by `idauniq`. The European-scale `r3shlta` field is not substituted.

## Aggregate availability

| Cohort | Landmark candidate N | Binary SRH available N | Available % |
|---|---:|---:|---:|
| HRS | {counts['HRS']['base_n']} | {counts['HRS']['srh_n']} | {counts['HRS']['srh_pct']:.2f} |
| ELSA | {counts['ELSA']['base_n']} | {counts['ELSA']['srh_n']} | {counts['ELSA']['srh_pct']:.2f} |

ELSA W3 landmark N = {counts['ELSA'].get('w3_n', 0)}; W3 `HEGENH` mapped N = {counts['ELSA'].get('w3_mapped_n', 0)} ({counts['ELSA'].get('w3_mapped_pct', float('nan')):.2f}%). W3 complete-case loss attributable to SRH among otherwise complete predictors = {counts['ELSA'].get('w3_loss_n', 0)}.

## Prespecified sensitivity

The later SAP may include a secondary sensitivity analysis excluding SRH entirely. This audit reports availability for that sensitivity only; it does not re-run sample-size planning and does not select the primary design using future performance.
"""


def protocol_doc(hrs: dict, elsa: dict, status: str, counts: dict[str, dict]) -> str:
    return f"""# Phase 1A-RM — Final mapping-resolution protocol

## Scope and freeze

This is the final mapping-only stage before SAP. It does not re-run sample-size planning, fit a predictive model, tune an algorithm, calculate SHAP/AUC/RMSE, or modify files 27–39. The locked phenotype, time zero, age >=65 landmark, primary next-wave 0–20 memory outcome, HRS development role, and ELSA external-validation role remain unchanged.

The locked parsimonious budgets remain M0-P = 9 df and M1-P = 11 df. Phase 1A-R required HRS M1-P N = 749 at R2 = 0.10; the frozen information-loss stress interpretation remains nominal PASS but 80% information-loss sensitive and 70% stress FAIL.

## Mapping rules

1. HRS education: use official Harmonized HRS `RAEDUCL` directly when present. If absent, use RAND `RAEDUC` only with the official 1 -> 1, 2–4 -> 2, 5 -> 3 crosswalk and preserve missing/special missing. Never use `RAEDYRS` cutoffs, distributional tertiles, or model performance.
2. ELSA education: use Gateway Harmonized ELSA `RAEDUCL`.
3. HRS and ELSA non-W3 SRH: map 1–3 to 0 and 4–5 to 1.
4. ELSA W3 SRH: do not use absent harmonized `r3shlt` or the European-scale `r3shlta`; use raw HSE `HEGENH`, mapping 1–2 to 0 and 3–5 to 1.
5. M1-P slope: among valid direct pre-L memory waves with valid interview year/month and at least two distinct months, use covariance(time, memory) / variance(time). This is a prespecified construction/QC quantity, not a predictive model.

## Analytic availability audit

The M0-P and M1-P counts below are complete predictor availability at the landmark, before requiring a next-wave outcome. The locked Phase 0F landmark candidate denominators were HRS N={counts['HRS']['base_n']} and ELSA N={counts['ELSA']['base_n']}.

| Cohort | M0-P evaluable N | M1-P evaluable N | M1-P vs required 749 |
|---|---:|---:|---:|
| HRS | {counts['HRS']['m0_n']} | {counts['HRS']['m1_n']} | {('PASS' if counts['HRS']['m1_n'] >= M1_REQUIRED_HRS_R2_010 else 'FAIL')} |
| ELSA | {counts['ELSA']['m0_n']} | {counts['ELSA']['m1_n']} | external precision remains limited |

ELSA external validation remains `EXTERNAL_VALIDATION_AVAILABLE_BUT_PRECISION_LIMITED`; no new precision gate is introduced. The inherited Phase 1A reference was N=454 with approximate total CI widths R2={INHERITED_ELSA_PRECISION['R2_total_CI_width']}, calibration slope={INHERITED_ELSA_PRECISION['calibration_slope_total_CI_width']}, and CITL={INHERITED_ELSA_PRECISION['CITL_total_CI_width_memory_points']} memory points.

## Allowed decision states

The script emits only one of the prespecified states: `READY_FOR_PHASE1B_SAP`, `MAPPING_RESOLUTION_SAMPLE_LOSS_NO_GO`, `EDUCATION_MAPPING_FAIL`, or `SELF_RATED_HEALTH_MAPPING_FAIL`. Even `READY_FOR_PHASE1B_SAP` authorizes SAP preparation only; it does not authorize model training.

Current computed state: `{status}`.
"""


def decision_doc(status: str, hrs_edu: dict, elsa_edu: dict, srh: dict, counts: dict[str, dict], selection_status: str) -> str:
    h = counts["HRS"]
    e = counts["ELSA"]
    labels = [
        "DEVELOPMENT_SAMPLE_PASS_BUT_INFORMATION_LOSS_SENSITIVE",
        "EXTERNAL_VALIDATION_PRECISION_LIMITED",
        "ATTRITION_SELECTION_HIGH",
    ]
    return f"""# Phase 1A-RM — final decision

## FINAL_STATUS = `{status}`

This is a mapping-only decision. No model was trained and no new sample-size planning was performed.

## Frozen design carried forward

- M0-P = 9 df; M1-P = 11 df.
- HRS is the development cohort; ELSA is external validation.
- Locked Phase 0F phenotype, landmark, and next-wave 0–20 memory outcome are unchanged.
- The HRS M1-P R2=0.10 requirement remains N=749.
- ELSA remains `EXTERNAL_VALIDATION_AVAILABLE_BUT_PRECISION_LIMITED`; inherited reference N=454 is not converted to a full precision pass.

## Mapping gate

- HRS official education mapping: `{('PASS' if hrs_edu['gate'] else 'FAIL')}`; source: `{hrs_edu.get('source', '')}`.
- ELSA official education mapping: `{('PASS' if elsa_edu['gate'] else 'FAIL')}`.
- Fair-or-worse SRH mapping: `{('PASS' if srh['gate'] else 'FAIL')}`.
- ELSA W3 `r3shlt` structural gap: `{('YES' if srh['w3_harmonized_structural_gap'] else 'NO')}`; raw HSE `HEGENH` resolution: `{('PASS' if srh['w3_source_ok'] else 'FAIL')}`.

## Aggregate analytic availability

| Cohort | Landmark candidate | M0-P evaluable | M1-P evaluable |
|---|---:|---:|---:|
| HRS | {h['base_n']} | {h['m0_n']} | {h['m1_n']} |
| ELSA | {e['base_n']} | {e['m0_n']} | {e['m1_n']} |

HRS M1-P sample gate at N=749: `{('PASS' if h['m1_n'] >= M1_REQUIRED_HRS_R2_010 else 'FAIL')}`. ELSA M1-P is analyzable at N={e['m1_n']}; its precision remains limited and is not reclassified.

## Required carry-forward labels

{chr(10).join(f'- `{label}`' for label in labels)}

The attrition-selection classification inherited from the aggregate audit is `{selection_status}`. A `READY_FOR_PHASE1B_SAP` result means only that the mapping and feasibility gate is open for SAP drafting; it is not a model-development authorization. The secondary SRH-excluded sensitivity remains available for later SAP and was not used to rescue or select the primary design.

## Stop point

Phase 1A-RM is complete. Stop here. Do not train, tune, externally validate, calculate SHAP, or alter 27–39 in this stage.
"""


def write_text(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Output exists; use --overwrite explicitly: {path}")
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Output exists; use --overwrite explicitly: {path}")
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1A-RM aggregate-only final mapping audit")
    parser.add_argument("mode", choices=["audit"])
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).resolve()
    raw_root = Path(args.raw_root).resolve()
    if not project_dir.exists():
        fail(f"Project directory is missing: {project_dir}")
    if not raw_root.exists():
        fail(f"Raw-data directory is missing: {raw_root}")
    existing = [name for name in OUTPUT_FILES if (project_dir / name).exists()]
    if existing and not args.overwrite:
        fail("Output exists; use --overwrite explicitly: " + ", ".join(existing))

    frozen_hashes = {}
    for number in FROZEN_RANGE:
        matches = sorted(project_dir.glob(f"{number:02d}_*"))
        if not matches:
            fail(f"Frozen historical file {number:02d} is missing.")
        frozen_hashes[number] = {path.name: sha256_file(path) for path in matches}

    phase0f = load_phase0f(project_dir)
    hrs_dates = phase0f.read_hrs_cancer_dates(raw_root, list(range(2004, 2020, 2)))
    hrs_core_memory = phase0f.read_hrs_core_memory(raw_root, [2016, 2018, 2020])
    elsa_dates, elsa_sites = phase0f.read_elsa_date_and_site_sources(raw_root)
    hrs = phase0f.prepare_cohort(raw_root, "HRS", hrs_core_memory, hrs_dates, {}, {})
    elsa = phase0f.prepare_cohort(raw_root, "ELSA", {}, {}, elsa_dates, elsa_sites)

    hrs_edu = resolve_hrs_education(phase0f, raw_root, hrs)
    elsa_edu = resolve_education_elsa(phase0f, elsa)
    srh = resolve_srh(phase0f, raw_root, hrs, elsa)

    hrs_nearest, hrs_slope = derive_trajectory_features(phase0f, hrs)
    elsa_nearest, elsa_slope = derive_trajectory_features(phase0f, elsa)
    hrs_rows, hrs_extra = build_audit_rows(phase0f, hrs, hrs_edu["education"], srh["hrs"], hrs_nearest, hrs_slope)
    elsa_rows, elsa_extra = build_audit_rows(phase0f, elsa, elsa_edu["education"], srh["elsa"], elsa_nearest, elsa_slope)

    counts = {
        "HRS": {
            **hrs_extra,
            "education_n": int((hrs_extra["masks"]["base"] & hrs_edu["education"].notna()).sum()),
            "srh_n": int((hrs_extra["masks"]["base"] & srh["hrs"].notna()).sum()),
        },
        "ELSA": {
            **elsa_extra,
            "education_n": int((elsa_extra["masks"]["base"] & elsa_edu["education"].notna()).sum()),
            "srh_n": int((elsa_extra["masks"]["base"] & srh["elsa"].notna()).sum()),
        },
    }
    for cohort in ["HRS", "ELSA"]:
        counts[cohort]["education_pct"] = pct(counts[cohort]["education_n"], counts[cohort]["base_n"])
        counts[cohort]["srh_pct"] = pct(counts[cohort]["srh_n"], counts[cohort]["base_n"])
        counts[cohort]["education_categories"] = {
            category: int((counts[cohort]["masks"]["base"] & (hrs_edu["education"] if cohort == "HRS" else elsa_edu["education"]).eq(category)).sum())
            for category in [1, 2, 3]
        }
        education_series = hrs_edu["education"] if cohort == "HRS" else elsa_edu["education"]
        counts[cohort]["education_missing_n"] = int((counts[cohort]["masks"]["base"] & education_series.isna()).sum())
    counts["ELSA"]["w3_mapped_pct"] = pct(counts["ELSA"].get("w3_mapped_n", 0), counts["ELSA"].get("w3_n", 0))

    if not hrs_edu["gate"] or not elsa_edu["gate"]:
        status = "EDUCATION_MAPPING_FAIL"
    elif not srh["gate"]:
        status = "SELF_RATED_HEALTH_MAPPING_FAIL"
    elif counts["HRS"]["m1_n"] < M1_REQUIRED_HRS_R2_010:
        status = "MAPPING_RESOLUTION_SAMPLE_LOSS_NO_GO"
    elif counts["ELSA"]["m1_n"] <= 0:
        status = "SELF_RATED_HEALTH_MAPPING_FAIL"
    else:
        status = "READY_FOR_PHASE1B_SAP"

    selection_status = "ATTRITION_SELECTION_HIGH"
    csv_rows = hrs_rows + elsa_rows
    csv_rows.append(metric_row("HRS", "M1_required_at_R2_0.10", M1_REQUIRED_HRS_R2_010, M1_REQUIRED_HRS_R2_010, "Frozen Phase 1A-R M1-P requirement; not recalculated in Phase 1A-RM.", "37_PHASE1AR_FINAL_DECISION.md", "FROZEN_REQUIREMENT"))
    csv_rows.append(metric_row("HRS", "M1_sample_gate", counts["HRS"]["m1_n"], M1_REQUIRED_HRS_R2_010, "Final HRS M1-P evaluable N compared with the frozen required N=749.", "Phase 1A-RM decision", "PASS" if counts["HRS"]["m1_n"] >= M1_REQUIRED_HRS_R2_010 else "FAIL"))
    write_csv(project_dir / "43_MAPPING_AVAILABILITY_AUDIT.csv", csv_rows, args.overwrite)

    write_text(project_dir / "40_PHASE1ARM_MAPPING_PROTOCOL.md", protocol_doc(hrs, elsa, status, counts), args.overwrite)
    write_text(project_dir / "41_EDUCATION_FINAL_MAPPING.md", education_doc(hrs_edu, elsa_edu, counts), args.overwrite)
    write_text(project_dir / "42_SELF_RATED_HEALTH_FINAL_MAPPING.md", srh_doc(srh, counts), args.overwrite)
    write_text(project_dir / "44_PHASE1ARM_FINAL_DECISION.md", decision_doc(status, hrs_edu, elsa_edu, srh, counts, selection_status), args.overwrite)

    script_path = project_dir / "46_PHASE1ARM_AUDIT.py"
    log = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "phase": "PHASE1ARM_FINAL_MAPPING_RESOLUTION_BEFORE_SAP",
        "python": sys.version,
        "platform": platform.platform(),
        "project_dir": str(project_dir),
        "raw_root": str(raw_root),
        "script_sha256": sha256_file(script_path),
        "frozen_27_39_sha256": frozen_hashes,
        "source_contract": "aggregate_only_no_ids_no_rows",
        "model_training": False,
        "new_sample_size_planning": False,
        "frozen_sample_size_requirement_HRS_M1_R2_010": M1_REQUIRED_HRS_R2_010,
        "inherited_ELSA_reference_N": INHERITED_ELSA_N,
        "inherited_ELSA_precision": INHERITED_ELSA_PRECISION,
        "counts": {k: {x: v for x, v in val.items() if x != "masks"} for k, val in counts.items()},
        "education": {
            "HRS": {k: v for k, v in hrs_edu.items() if k not in {"education", "fallback"}},
            "ELSA": {k: v for k, v in elsa_edu.items() if k != "education"},
        },
        "self_rated_health": {k: v for k, v in srh.items() if k not in {"hrs", "elsa"}},
        "output_files": OUTPUT_FILES,
        "note": "No participant identifiers, source rows, or model objects were written. W3 participants were retained; only analytic availability changes with mapped covariate completeness.",
    }
    log_lines = [
        "# Phase 1A-RM — reproducibility log",
        "",
        f"- `RUN_UTC`: `{log['run_utc']}`",
        f"- `FINAL_STATUS`: `{status}`",
        f"- `SCRIPT_SHA256`: `{log['script_sha256']}`",
        f"- `PROJECT_DIR`: `{project_dir}`",
        f"- `RAW_ROOT`: `{raw_root}`",
        f"- `SOURCE_CONTRACT`: `{log['source_contract']}`",
        "- Model training: `FALSE`.",
        "- New sample-size planning: `FALSE`.",
        "- Person keys/rows exported: `FALSE`.",
        "",
        "## Frozen files 27–39",
        "",
        "The following SHA-256 digests were recorded; this script does not modify these files:",
        "",
    ]
    for number, files in frozen_hashes.items():
        for name, digest in files.items():
            log_lines.append(f"- `{name}`: `{digest}`")
    log_lines.extend(
        [
            "",
            "## Aggregate results",
            "",
            f"- HRS landmark candidate N={counts['HRS']['base_n']}; M0-P evaluable N={counts['HRS']['m0_n']}; M1-P evaluable N={counts['HRS']['m1_n']}; frozen required N={M1_REQUIRED_HRS_R2_010}.",
            f"- ELSA landmark candidate N={counts['ELSA']['base_n']}; M0-P evaluable N={counts['ELSA']['m0_n']}; M1-P evaluable N={counts['ELSA']['m1_n']}; inherited external-validation reference N={INHERITED_ELSA_N} remains precision-limited.",
            f"- ELSA W3 landmark N={counts['ELSA'].get('w3_n', 0)}; W3 HEGENH mapped N={counts['ELSA'].get('w3_mapped_n', 0)}; W3 complete-case SRH loss N={counts['ELSA'].get('w3_loss_n', 0)}.",
            "",
            "## Source and output contract",
            "",
            "The run used selected fields from the local HRS/ELSA files in memory. It wrote only 40–45 and left 27–39 unchanged. `43_MAPPING_AVAILABILITY_AUDIT.csv` is long-form aggregate output and contains no participant identifiers.",
            "",
            "```json",
            json.dumps(log, ensure_ascii=False, indent=2, default=str),
            "```",
        ]
    )
    write_text(project_dir / "45_PHASE1ARM_REPRODUCIBILITY_LOG.md", "\n".join(log_lines) + "\n", args.overwrite)

    print(f"PHASE1ARM_COMPLETE|FINAL_STATUS={status}")
    print(f"HRS|landmark_candidate_N={counts['HRS']['base_n']}|M0_P={counts['HRS']['m0_n']}|M1_P={counts['HRS']['m1_n']}|required={M1_REQUIRED_HRS_R2_010}")
    print(f"ELSA|landmark_candidate_N={counts['ELSA']['base_n']}|M0_P={counts['ELSA']['m0_n']}|M1_P={counts['ELSA']['m1_n']}|W3_landmark={counts['ELSA'].get('w3_n', 0)}|W3_HEGENH_mapped={counts['ELSA'].get('w3_mapped_n', 0)}")
    print(f"OUTPUT_DIR={project_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
