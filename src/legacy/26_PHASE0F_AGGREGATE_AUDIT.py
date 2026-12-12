"""Phase 0F aggregate-only incident-cancer and attrition salvage audit.

This script is intentionally restricted to the pre-modeling gate. It reads
selected local HRS/ELSA fields, including HRS Core fixed-width files directly
from nested ZIP members in memory, and writes only aggregate CSV outputs.
No participant identifiers, row-level records, model objects, predictions, or
machine-learning results are written.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


OBSERVED = {"HRS": {1, 2, 3}, "ELSA": {1}}
DIRECT_STATUS = {"HRS": {1, 2}, "ELSA": {1}}
PROXY_ZERO = 0
KNOWN_DEATH = {5, 6}
ORDINARY_NONRESPONSE = {4, 7}
PUBLISHED_REFERENCE = {"HRS": 1882, "ELSA": 895}


def fail(message: str) -> None:
    raise RuntimeError(message)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def valid_binary(series: pd.Series) -> pd.Series:
    return numeric(series).isin([0, 1])


def safe_int(value) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def path_from_root(raw_root: Path, path_text: str) -> Path:
    p = Path(path_text)
    return p if p.is_absolute() else raw_root / p


def read_stata_selected(path: Path, wanted: list[str], chunksize: int = 10000) -> pd.DataFrame:
    """Read only named fields, case-insensitively, without writing a copy."""
    if not path.exists():
        fail(f"Source file is missing: {path}")
    meta = pd.read_stata(str(path), iterator=True, convert_categoricals=False)
    available = list(meta.variable_labels().keys())
    lower = {x.lower(): x for x in available}
    selected = []
    for name in wanted:
        actual = lower.get(name.lower())
        if actual is not None and actual not in selected:
            selected.append(actual)
    if not selected:
        fail(f"No requested fields were found in {path}")
    reader = pd.read_stata(
        str(path),
        columns=selected,
        convert_categoricals=False,
        iterator=True,
        chunksize=chunksize,
    )
    chunks = []
    for chunk in reader:
        chunks.append(chunk)
    out = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=selected)
    out.columns = [str(x).lower() for x in out.columns]
    return out


def normalize_numeric_key(series: pd.Series, width: int | None = None) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce").astype("Int64").astype("string")
    if width is not None:
        num = num.str.zfill(width)
    return num


def normalize_text_key(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def make_hhhidpn_key(series: pd.Series) -> pd.Series:
    return normalize_numeric_key(series, 9)


def column(df: pd.DataFrame, name: str, default=np.nan) -> pd.Series:
    if name.lower() in df.columns:
        return numeric(df[name.lower()])
    return pd.Series(default, index=df.index, dtype="float64")


def fixed_width_specs(dct_text: str) -> list[dict]:
    specs = []
    pattern = re.compile(
        r'^\s*_column\((\d+)\)\s+(\S+)\s+(\S+)\s+(%[^\s]+)\s+"([^"]*)"'
    )
    for line in dct_text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        start, type_token, name, fmt, label = match.groups()
        if type_token.lower().startswith("str"):
            width = int(type_token[3:])
        else:
            fmt_width = re.search(r"%([0-9]+)", fmt)
            if not fmt_width:
                continue
            width = int(fmt_width.group(1))
        specs.append(
            {
                "name": name.upper(),
                "start": int(start) - 1,
                "end": int(start) - 1 + width,
                "label": label.strip(),
            }
        )
    return specs


def nested_member(archive: ZipFile, name: str) -> bytes:
    names = {x.lower(): x for x in archive.namelist()}
    actual = names.get(name.lower())
    if actual is None:
        fail(f"Nested ZIP member is missing: {name}")
    return archive.read(actual)


def choose_label_spec(specs: list[dict], label: str) -> dict:
    matches = [x for x in specs if x["label"].strip() == label]
    if not matches:
        fail(f"Fixed-width label is missing: {label}")
    return matches[0]


def read_hrs_core_module(
    raw_root: Path,
    year: int,
    module: str,
    target_labels: list[str],
) -> pd.DataFrame:
    tag = f"{year % 100:02d}"
    outer_path = raw_root / "HRS" / "01_Core_Waves" / "ZIP" / f"h{tag}core.zip"
    if not outer_path.exists():
        fail(f"HRS Core ZIP is missing: {outer_path}")
    with ZipFile(outer_path) as outer:
        data_zip = nested_member(outer, f"h{tag}da.zip")
        stata_zip = nested_member(outer, f"h{tag}sta.zip")
    with ZipFile(BytesIO(data_zip)) as data_archive:
        raw = nested_member(data_archive, f"H{tag}{module}.da")
    with ZipFile(BytesIO(stata_zip)) as stata_archive:
        dct = nested_member(stata_archive, f"H{tag}{module}.dct").decode("latin1")

    specs = fixed_width_specs(dct)
    chosen = [choose_label_spec(specs, label) for label in target_labels]
    by_name = {x["name"]: x for x in specs}
    for id_name in ("HHID", "PN"):
        if id_name not in by_name:
            fail(f"HRS Core ID field is missing in H{tag}{module}")
        chosen.append(by_name[id_name])
    unique = {x["name"]: x for x in chosen}
    chosen = sorted(unique.values(), key=lambda x: x["start"])
    data = pd.read_fwf(
        BytesIO(raw),
        colspecs=[(x["start"], x["end"]) for x in chosen],
        names=[x["name"] for x in chosen],
        header=None,
        dtype=str,
    )
    data["key"] = data["HHID"].astype("string").str.strip() + data["PN"].astype("string").str.strip()
    return data


def read_hrs_cancer_dates(raw_root: Path, follow_years: list[int]) -> dict[int, pd.DataFrame]:
    out = {}
    for year in follow_years:
        raw = read_hrs_core_module(
            raw_root,
            year,
            "C_R",
            [
                "NEW CANCER EXCLUDING SKIN",
                "YEAR RECENT CANCER",
                "MONTH RECENT CANCER",
            ],
        )
        non_id = [x for x in raw.columns if x not in {"HHID", "PN", "key"}]
        raw = raw.rename(
            columns={non_id[0]: "core_new_cancer", non_id[1]: "diag_year", non_id[2]: "diag_month"}
        )
        for name in ("core_new_cancer", "diag_year", "diag_month"):
            raw[name] = numeric(raw[name])
        out[(year - 1990) // 2] = raw[["key", "core_new_cancer", "diag_year", "diag_month"]]
    return out


def read_hrs_core_memory(raw_root: Path, years: list[int]) -> dict[int, pd.DataFrame]:
    out = {}
    for year in years:
        raw = read_hrs_core_module(
            raw_root,
            year,
            "D_R",
            ["NUMBER GOOD - IMMEDIATE", "NUMBER GOOD - DELAYED"],
        )
        non_id = [x for x in raw.columns if x not in {"HHID", "PN", "key"}]
        raw = raw.rename(columns={non_id[0]: "immediate", non_id[1]: "delayed"})
        raw["immediate"] = numeric(raw["immediate"])
        raw["delayed"] = numeric(raw["delayed"])
        raw.loc[~raw["immediate"].between(0, 10), "immediate"] = np.nan
        raw.loc[~raw["delayed"].between(0, 10), "delayed"] = np.nan
        out[(year - 1990) // 2] = raw[["key", "immediate", "delayed"]]
    return out


def source_file_for_wave(raw_root: Path, wave: int) -> Path:
    base = raw_root / "ELSA" / "01_SN5050_Full_Release" / "UKDA-5050-stata" / "stata" / "stata13_se"
    candidates = sorted(base.glob(f"wave_{wave}_*.dta"))
    if not candidates:
        fail(f"ELSA source file for wave {wave} is missing under {base}")
    preferred = [x for x in candidates if "core" in x.name.lower()]
    return preferred[0] if preferred else candidates[0]


def read_elsa_date_and_site_sources(raw_root: Path) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    dates = {}
    sites = {}
    date_fields = {
        2: ["idauniq", "HeAggR", "HeAggRY"],
        3: ["idauniq", "heaggr", "heaggry"],
    }
    site_fields = {
        1: ["idauniq", "hecana"],
        2: ["idauniq", "HeCana"],
        3: ["idauniq", "hecanaa"],
        4: ["idauniq", "hecanaar"],
        5: ["idauniq", "hecanaar"],
        6: ["idauniq", "hecanaar"],
        7: ["idauniq", "hecanaar"],
        8: ["idauniq", "hecanaar"],
        9: ["idauniq", "hecanaar"],
    }
    for wave, wanted in date_fields.items():
        path = source_file_for_wave(raw_root, wave)
        data = read_stata_selected(path, wanted)
        if "idauniq" not in data.columns:
            fail(f"ELSA ID is missing in {path}")
        data["key"] = normalize_text_key(data["idauniq"])
        fields = [x for x in data.columns if x != "idauniq" and x != "key"]
        if len(fields) != 2:
            fail(f"ELSA date fields were not resolved in {path}")
        data[fields] = data[fields].apply(numeric)
        data = data.rename(columns={fields[0]: "diag_month", fields[1]: "diag_year"})
        dates[wave] = data[["key", "diag_month", "diag_year"]]
    for wave, wanted in site_fields.items():
        path = source_file_for_wave(raw_root, wave)
        data = read_stata_selected(path, wanted)
        if "idauniq" not in data.columns:
            continue
        data["key"] = normalize_text_key(data["idauniq"])
        fields = [x for x in data.columns if x not in {"idauniq", "key"}]
        if fields:
            data = data.rename(columns={fields[0]: "site"})
            data["site"] = numeric(data["site"])
            sites[wave] = data[["key", "site"]]
    return dates, sites


def build_wave_matrix(df: pd.DataFrame, template: str, waves: list[int]) -> dict[int, pd.Series]:
    out = {}
    for wave in waves:
        name = template.format(wave=wave).lower()
        out[wave] = column(df, name)
    return out


def build_memory_matrix(
    df: pd.DataFrame,
    cohort: str,
    waves: list[int],
    direct: dict[int, pd.Series],
    core_memory: dict[int, pd.DataFrame] | None = None,
) -> dict[int, pd.Series]:
    out = {}
    core_memory = core_memory or {}
    for wave in waves:
        immediate = column(df, f"r{wave}imrc")
        delayed = column(df, f"r{wave}dlrc")
        if cohort == "HRS" and wave in core_memory:
            core = core_memory[wave].set_index("key")
            key_values = df["key"]
            core_i = key_values.map(core["immediate"])
            core_d = key_values.map(core["delayed"])
            immediate = immediate.where(immediate.between(0, 10), core_i)
            delayed = delayed.where(delayed.between(0, 10), core_d)
        valid = immediate.between(0, 10) & delayed.between(0, 10) & direct[wave]
        score = immediate + delayed
        score = score.where(valid)
        out[wave] = score
    return out


def baseline_flags(df: pd.DataFrame, cohort: str) -> dict[str, pd.Series]:
    bw = 6 if cohort == "HRS" else 1
    status = column(df, f"r{bw}iwstat")
    proxy = column(df, f"r{bw}proxy")
    cancer = column(df, f"r{bw}cancre")
    observed = status.isin(OBSERVED[cohort])
    direct = observed & status.isin(DIRECT_STATUS[cohort]) & proxy.eq(PROXY_ZERO)
    cancer_free = direct & cancer.eq(0)
    age = column(df, f"r{bw}agey_e" if cohort == "HRS" else f"r{bw}agey")
    age50 = age.between(50, 120)
    age65 = age.between(65, 120)
    im = column(df, f"r{bw}imrc")
    dl = column(df, f"r{bw}dlrc")
    memory = im.between(0, 10) & dl.between(0, 10)
    sex = column(df, "ragender")
    race = column(df, "raracem")
    if cohort == "HRS":
        educ_years = column(df, "raedyrs")
        education4 = pd.Series(np.nan, index=df.index)
        education4 = education4.mask(educ_years.between(0, 11), 1)
        education4 = education4.mask(educ_years.eq(12), 2)
        education4 = education4.mask(educ_years.between(13, 15), 3)
        education4 = education4.mask(educ_years.ge(16), 4)
        education3 = column(df, "raeduc")
        education3 = education3.where(education3.isin([1, 2, 3, 4, 5]))
        marital = column(df, "r6mstat")
        race_ok = race.isin([1, 2, 3, 4, 5])
    else:
        educ_raw = column(df, "raeduc_e")
        education4 = educ_raw.map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4})
        education3 = column(df, "raeducl").where(column(df, "raeducl").isin([1, 2, 3]))
        marital = column(df, "r1mstat")
        race_ok = race.isin([1, 4])
    smoke = column(df, f"r{bw}smokev").isin([0, 1])
    comorbidity_names = [f"r{bw}{x}" for x in ["hibpe", "diabe", "hearte", "stroke"]]
    comorbidity_ok = pd.concat([column(df, x).isin([0, 1]) for x in comorbidity_names], axis=1).all(axis=1)
    complete_paper = (
        cancer_free
        & age50
        & memory
        & sex.isin([1, 2])
        & race_ok
        & marital.between(1, 8)
        & education4.between(1, 4)
        & smoke
        & comorbidity_ok
    )
    return {
        "status": status,
        "proxy": proxy,
        "observed": observed,
        "direct": direct,
        "cancer_free": cancer_free,
        "age": age,
        "age50": age50,
        "age65": age65,
        "memory": memory,
        "education4": education4,
        "education3": education3,
        "marital": marital,
        "race_ok": race_ok,
        "complete_paper": complete_paper,
    }


def first_direct_report(
    df: pd.DataFrame,
    cohort: str,
    baseline: pd.Series,
    follow_waves: list[int],
) -> pd.DataFrame:
    """First positive report after a valid baseline zero, current interview direct."""
    result = pd.DataFrame(index=df.index)
    result["event_wave"] = np.nan
    result["last_zero_wave"] = np.nan
    result["event_dispute"] = np.nan
    result["event_proxy_excluded"] = 0
    status_matrix = {wave: column(df, f"r{wave}iwstat") for wave in follow_waves}
    proxy_matrix = {wave: column(df, f"r{wave}proxy") for wave in follow_waves}
    cancer_matrix = {wave: column(df, f"r{wave}cancre") for wave in follow_waves}
    dispute_matrix = {wave: column(df, f"r{wave}cancrf") for wave in follow_waves}
    for idx in df.index[baseline]:
        seen_positive = False
        last_zero = 6 if cohort == "HRS" else 1
        for wave in follow_waves:
            status = status_matrix[wave].at[idx]
            proxy = proxy_matrix[wave].at[idx]
            cancer = cancer_matrix[wave].at[idx]
            if status not in OBSERVED[cohort] or cancer not in (0, 1):
                continue
            if cancer == 1:
                dispute = dispute_matrix[wave].at[idx]
                if not seen_positive and proxy == PROXY_ZERO and (pd.isna(dispute) or dispute == 0):
                    result.at[idx, "event_wave"] = wave
                    result.at[idx, "last_zero_wave"] = last_zero
                    result.at[idx, "event_dispute"] = 0 if pd.isna(dispute) else dispute
                    break
                if not seen_positive and proxy != PROXY_ZERO:
                    result.at[idx, "event_proxy_excluded"] = 1
                seen_positive = True
            else:
                if not seen_positive:
                    last_zero = wave
    return result


def attach_timing(
    info: pd.DataFrame,
    df: pd.DataFrame,
    cohort: str,
    date_sources: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    out = info.copy()
    out["timing_status"] = ""
    out["diagnosis_date_supported"] = 0
    out["diagnosis_year"] = np.nan
    out["diagnosis_month"] = np.nan
    for wave in sorted(set(info["event_wave"].dropna().astype(int))):
        rows = info.index[info["event_wave"].eq(wave)]
        if not len(rows):
            continue
        keys = df.loc[rows, "key"]
        source = date_sources.get(wave)
        if source is None:
            # The report wave and the last valid cancer-free wave still define
            # an interval even when the source-specific month/year item is not
            # available in that later wave.
            out.loc[rows, "timing_status"] = "INTERVAL_CENSORED_DIAGNOSIS"
            continue
        source = source.drop_duplicates("key").set_index("key")
        year = keys.map(source["diag_year"])
        month = keys.map(source["diag_month"])
        valid = year.between(1900, 2030) & month.between(1, 12)
        out.loc[rows, "diagnosis_year"] = year.to_numpy()
        out.loc[rows, "diagnosis_month"] = month.to_numpy()
        out.loc[rows, "diagnosis_date_supported"] = valid.astype(int).to_numpy()
        out.loc[rows, "timing_status"] = np.where(
            valid.to_numpy(), "TRUE_DATE_SUPPORTED", "INTERVAL_CENSORED_DIAGNOSIS"
        )
    out.loc[out["event_wave"].isna(), "timing_status"] = ""
    return out


def event_wave_value(df: pd.DataFrame, values: dict[int, pd.Series], wave_series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for wave, series in values.items():
        mask = wave_series.eq(wave)
        out.loc[mask] = series.loc[mask]
    return out


def event_date_status_counts(info: pd.DataFrame) -> dict[str, int]:
    values = info.loc[info["event_wave"].notna(), "timing_status"]
    return values.value_counts().to_dict()


def prepare_cohort(
    raw_root: Path,
    cohort: str,
    hrs_core_memory: dict[int, pd.DataFrame],
    hrs_dates: dict[int, pd.DataFrame],
    elsa_dates: dict[int, pd.DataFrame],
    elsa_sites: dict[int, pd.DataFrame],
) -> dict:
    if cohort == "HRS":
        source = raw_root / "HRS" / "07_RAND_Longitudinal" / "randhrs1992_2022v1.dta"
        waves = list(range(6, 16))
        follow = list(range(7, 15))
        wanted = ["hhidpn", "ragender", "raeduc", "raedyrs", "raracem", "rahispan"]
        for wave in waves:
            wanted += [
                f"r{wave}{x}"
                for x in [
                    "iwstat",
                    "proxy",
                    "iwendy",
                    "iwendm",
                    "agey_e",
                    "cancre",
                    "cancrf",
                    "imrc",
                    "dlrc",
                    "shlt",
                    "mobila",
                    "iadl5a",
                    "cesd",
                    "smokev",
                    "smoken",
                    "hibpe",
                    "diabe",
                    "lunge",
                    "hearte",
                    "stroke",
                    "arthre",
                    "mstat",
                ]
            ]
        df = read_stata_selected(source, wanted)
        if "hhidpn" not in df.columns:
            fail("HRS hhidpn is missing from RAND")
        df["key"] = make_hhhidpn_key(df["hhidpn"])
        for name in df.columns:
            if name not in {"hhidpn", "key"}:
                df[name] = numeric(df[name])
        baseline = baseline_flags(df, cohort)
        direct = {}
        status = {}
        proxy = {}
        for wave in waves:
            status[wave] = column(df, f"r{wave}iwstat")
            proxy[wave] = column(df, f"r{wave}proxy")
            direct[wave] = status[wave].isin(DIRECT_STATUS[cohort]) & proxy[wave].eq(PROXY_ZERO)
        memory = build_memory_matrix(df, cohort, waves, direct, hrs_core_memory)
        date_sources = hrs_dates
        site_sources = {}
        baseline_wave = 6
        age_name = "agey_e"
    else:
        source = raw_root / "ELSA" / "01_SN5050_Full_Release" / "UKDA-5050-stata" / "stata" / "stata13_se" / "gh_elsa_h.dta"
        waves = list(range(1, 11))
        follow = list(range(2, 10))
        wanted = ["idauniq", "ragender", "raracem", "raeduc_e", "raeducl"]
        for wave in waves:
            wanted += [
                f"r{wave}{x}"
                for x in [
                    "iwstat",
                    "proxy",
                    "iwy",
                    "iwm",
                    "agey",
                    "cancre",
                    "cancrf",
                    "imrc",
                    "dlrc",
                    "shlt",
                    "mobilseva",
                    "iadlfoura",
                    "cesd",
                    "smokev",
                    "smoken",
                    "hibpe",
                    "diabe",
                    "lunge",
                    "hearte",
                    "stroke",
                    "arthre",
                    "mstat",
                ]
            ]
        df = read_stata_selected(source, wanted)
        if "idauniq" not in df.columns:
            fail("ELSA idauniq is missing from Gateway")
        df["key"] = normalize_text_key(df["idauniq"])
        for name in df.columns:
            if name not in {"idauniq", "key"}:
                df[name] = numeric(df[name])
        baseline = baseline_flags(df, cohort)
        direct = {}
        status = {}
        proxy = {}
        for wave in waves:
            status[wave] = column(df, f"r{wave}iwstat")
            proxy[wave] = column(df, f"r{wave}proxy")
            direct[wave] = status[wave].isin(DIRECT_STATUS[cohort]) & proxy[wave].eq(PROXY_ZERO)
        memory = build_memory_matrix(df, cohort, waves, direct)
        date_sources = elsa_dates
        site_sources = elsa_sites
        baseline_wave = 1
        age_name = "agey"

    info = first_direct_report(df, cohort, baseline["cancer_free"], follow)
    info = attach_timing(info, df, cohort, date_sources)
    info["event_key"] = df["key"]
    info["event_age"] = event_wave_value(
        df,
        {w: column(df, f"r{w}{age_name}") for w in waves},
        info["event_wave"],
    )
    info["event_memory"] = event_wave_value(df, memory, info["event_wave"])
    pre_count = pd.Series(0, index=df.index, dtype="int64")
    for idx in df.index[info["event_wave"].notna()]:
        event_wave = int(info.at[idx, "event_wave"])
        candidates = [w for w in waves if baseline_wave <= w < event_wave]
        pre_count.at[idx] = sum(bool(memory[w].at[idx]) for w in candidates)
    info["pre_cancer_direct_memory_N"] = pre_count
    info["age_ge_65"] = info["event_age"].between(65, 120)
    info["l_memory_available"] = info["event_memory"].notna()
    info["next_wave"] = info["event_wave"] + 1
    info["next_scheduled"] = info["next_wave"].isin(waves)
    info["next_direct"] = False
    info["next_memory"] = np.nan
    for wave in waves:
        mask = info["next_wave"].eq(wave)
        if mask.any():
            info.loc[mask, "next_direct"] = direct[wave].loc[mask].to_numpy()
            info.loc[mask, "next_memory"] = memory[wave].loc[mask].to_numpy()
    info["next_direct_memory"] = info["next_direct"] & info["next_memory"].notna()
    info["decline_change"] = info["next_memory"] - info["event_memory"]
    # Current project source-level selection variables, captured at L/event wave.
    edu3 = baseline["education3"]
    age_at_l = info["event_age"]
    mobility = pd.Series(np.nan, index=df.index)
    iadl = pd.Series(np.nan, index=df.index)
    depression = pd.Series(np.nan, index=df.index)
    chronic = pd.Series(np.nan, index=df.index)
    for wave in waves:
        mask = info["event_wave"].eq(wave)
        if not mask.any():
            continue
        if cohort == "HRS":
            mob_raw = column(df, f"r{wave}mobila")
            iadl_raw = column(df, f"r{wave}iadl5a")
        else:
            mob_raw = column(df, f"r{wave}mobilseva")
            iadl_raw = column(df, f"r{wave}iadlfoura")
        mobility.loc[mask] = np.where(mob_raw.loc[mask].between(0, 5), (mob_raw.loc[mask] > 0).astype(float), np.nan)
        iadl.loc[mask] = np.where(iadl_raw.loc[mask].between(0, 9), (iadl_raw.loc[mask] > 0).astype(float), np.nan)
        depression.loc[mask] = column(df, f"r{wave}cesd").loc[mask].to_numpy()
        coms = pd.concat(
            [column(df, f"r{wave}{x}") for x in ["hibpe", "diabe", "lunge", "hearte", "stroke", "arthre"]],
            axis=1,
        )
        complete = coms.isin([0, 1]).all(axis=1)
        chronic.loc[mask] = coms.sum(axis=1).where(complete).loc[mask].to_numpy()
    info["age_at_L"] = age_at_l
    info["education_at_L"] = edu3
    info["memory_at_L"] = info["event_memory"]
    info["mobility_at_L"] = mobility
    info["iadl_at_L"] = iadl
    info["depression_at_L"] = depression
    info["chronic_at_L"] = chronic
    info["status_next"] = np.nan
    info["proxy_next"] = np.nan
    for wave in waves:
        mask = info["next_wave"].eq(wave)
        if mask.any():
            info.loc[mask, "status_next"] = status[wave].loc[mask].to_numpy()
            info.loc[mask, "proxy_next"] = proxy[wave].loc[mask].to_numpy()
    return {
        "cohort": cohort,
        "df": df,
        "baseline": baseline,
        "info": info,
        "direct": direct,
        "status": status,
        "proxy": proxy,
        "memory": memory,
        "waves": waves,
        "follow": follow,
        "baseline_wave": baseline_wave,
        "date_sources": date_sources,
        "site_sources": site_sources,
    }


def smd(a: pd.Series, b: pd.Series) -> float:
    a = numeric(a).dropna()
    b = numeric(b).dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if not np.isfinite(pooled) or pooled == 0:
        return 0.0 if a.mean() == b.mean() else np.nan
    return float((a.mean() - b.mean()) / pooled)


def metric_row(
    res: dict,
    metric: str,
    values: pd.Series,
    observed: pd.Series,
    eligible: pd.Series,
) -> dict:
    a = numeric(values[observed & eligible]).dropna()
    b = numeric(values[eligible & ~observed]).dropna()
    return {
        "cohort": res["cohort"],
        "preferred_phenotype": "LEVEL2_INTERVAL_CENSORED_FIRST_REPORT",
        "metric": metric,
        "next_wave_direct_memory_observed_N": int(len(a)),
        "next_wave_direct_memory_observed_mean": float(a.mean()) if len(a) else np.nan,
        "next_wave_direct_memory_observed_SD": float(a.std(ddof=1)) if len(a) > 1 else np.nan,
        "next_wave_direct_memory_not_observed_N": int(len(b)),
        "next_wave_direct_memory_not_observed_mean": float(b.mean()) if len(b) else np.nan,
        "next_wave_direct_memory_not_observed_SD": float(b.std(ddof=1)) if len(b) > 1 else np.nan,
        "standardized_mean_difference": smd(a, b),
    }


def selection_audit(res: dict) -> pd.DataFrame:
    info = res["info"]
    eligible = info["event_wave"].notna() & info["age_ge_65"] & info["pre_cancer_direct_memory_N"].ge(2) & info["l_memory_available"]
    observed = eligible & info["next_direct_memory"]
    rows = [
        metric_row(res, "age_at_L_years", info["age_at_L"], observed, eligible),
        metric_row(res, "L_memory_0_to_20", info["memory_at_L"], observed, eligible),
        metric_row(res, "education_level_1_less_than_upper_secondary", info["education_at_L"].eq(1).astype(float), observed, eligible),
        metric_row(res, "education_level_2_upper_secondary_or_vocational", info["education_at_L"].eq(2).astype(float), observed, eligible),
        metric_row(res, "education_level_3_tertiary", info["education_at_L"].eq(3).astype(float), observed, eligible),
        metric_row(res, "mobility_any_difficulty", info["mobility_at_L"], observed, eligible),
        metric_row(res, "IADL_any_difficulty", info["iadl_at_L"], observed, eligible),
        metric_row(res, "depression_CESD", info["depression_at_L"], observed, eligible),
        metric_row(res, "multimorbidity_count_0_to_6", info["chronic_at_L"], observed, eligible),
    ]
    out = pd.DataFrame(rows)
    max_smd = np.nanmax(np.abs(out["standardized_mean_difference"].to_numpy())) if len(out) else np.nan
    a = info.loc[observed, "memory_at_L"].dropna()
    b = info.loc[eligible & ~observed, "memory_at_L"].dropna()
    memory_gap = abs(a.mean() - b.mean()) if len(a) and len(b) else np.nan
    if np.isfinite(max_smd) and (max_smd >= 0.20 or memory_gap >= 1):
        status = "ATTRITION_SELECTION_HIGH"
    elif np.isfinite(max_smd) and (max_smd >= 0.10 or memory_gap >= 0.5):
        status = "ATTRITION_SELECTION_MODERATE"
    else:
        status = "ATTRITION_SELECTION_LOW"
    out["eligible_M1_N"] = int(eligible.sum())
    out["max_absolute_SMD"] = max_smd
    out["absolute_memory_mean_gap"] = memory_gap
    out["selection_status"] = status
    return out


def preferred_funnel_rows(res: dict) -> list[dict]:
    info = res["info"]
    event = info["event_wave"].notna()
    age = event & info["age_ge_65"]
    pre2 = age & info["pre_cancer_direct_memory_N"].ge(2)
    m1 = pre2 & info["l_memory_available"]
    next_direct = m1 & info["next_direct_memory"]
    continuous = next_direct & info["decline_change"].notna()
    change = info.loc[continuous, "decline_change"]
    sd_change = float(change.std(ddof=1)) if len(change) > 1 else np.nan
    threshold = -0.5 * sd_change if np.isfinite(sd_change) else np.nan
    decline_event = continuous & info["decline_change"].le(threshold) if np.isfinite(threshold) else pd.Series(False, index=info.index)
    cohort = res["cohort"]
    return [
        {"cohort": cohort, "stage": "preferred_initial_N", "N": int(event.sum()), "definition": "baseline direct cancer-free plus first direct positive cancer-report transition", "reason_code": "DEFINITION_DIFFERENCE"},
        {"cohort": cohort, "stage": "age_ge_65_at_L_N", "N": int(age.sum()), "definition": "age at direct cancer-report landmark >=65", "reason_code": ""},
        {"cohort": cohort, "stage": "at_least_2_pre_cancer_direct_cognition_N", "N": int(pre2.sum()), "definition": "at least two valid direct memory waves before report landmark", "reason_code": ""},
        {"cohort": cohort, "stage": "M1_evaluable_N", "N": int(m1.sum()), "definition": "pre-cancer trajectory criterion plus valid direct landmark memory", "reason_code": ""},
        {"cohort": cohort, "stage": "next_wave_direct_cognition_N", "N": int(next_direct.sum()), "definition": "scheduled next wave with direct respondent and valid immediate plus delayed recall", "reason_code": ""},
        {"cohort": cohort, "stage": "continuous_outcome_N", "N": int(continuous.sum()), "definition": "valid direct next-wave memory change", "reason_code": ""},
        {"cohort": cohort, "stage": "decline_0_5_SD_event_N", "N": int(decline_event.sum()), "definition": f"next minus landmark memory <= -0.5 SD; SD={sd_change:.6g}; threshold={threshold:.6g}", "reason_code": ""},
    ]


def comparator_funnel_rows(res: dict) -> list[dict]:
    base = res["baseline"]
    info = res["info"]
    cohort = res["cohort"]
    source_n = len(res["df"])
    event = info["event_wave"].notna()
    complete_event = event & base["complete_paper"]
    event_exact = complete_event & info["timing_status"].eq("TRUE_DATE_SUPPORTED")
    event_interval = complete_event & info["timing_status"].eq("INTERVAL_CENSORED_DIAGNOSIS")
    rows = [
        {"cohort": cohort, "stage": "source_rows", "N": source_n, "status": "LOCAL_AGGREGATE", "reason_code": "", "published_reference_N": "", "notes": "Rows in selected source file; no row-level output."},
        {"cohort": cohort, "stage": "baseline_direct_respondent", "N": int(base["direct"].sum()), "status": "LOCAL_AGGREGATE", "reason_code": "", "published_reference_N": "", "notes": "2002 baseline direct interview operationalization."},
        {"cohort": cohort, "stage": "baseline_no_cancer_history", "N": int(base["cancer_free"].sum()), "status": "LOCAL_AGGREGATE", "reason_code": "", "published_reference_N": "", "notes": "Valid cancer-ever=0; missing is not treated as cancer-free."},
        {"cohort": cohort, "stage": "baseline_age_ge_50", "N": int((base["cancer_free"] & base["age50"]).sum()), "status": "LOCAL_AGGREGATE", "reason_code": "", "published_reference_N": "", "notes": "Age at 2002 baseline >=50."},
        {"cohort": cohort, "stage": "baseline_complete_paper_covariates_approximation", "N": int(base["complete_paper"].sum()), "status": "APPROXIMATION_NOT_EXACT_REPRODUCTION", "reason_code": "MAPPING_UNRESOLVED", "published_reference_N": "", "notes": "Operational completeness for age, memory, sex, race, marital status, four-level education, ever smoking, hypertension, diabetes, heart disease, and stroke; paper-derived adjusted-memory model not rebuilt."},
        {"cohort": cohort, "stage": "first_direct_report_transition_through_2018", "N": int(complete_event.sum()), "status": "LOCAL_AGGREGATE", "reason_code": "DEFINITION_DIFFERENCE", "published_reference_N": PUBLISHED_REFERENCE[cohort], "notes": "First valid direct positive cancer-ever report after baseline zero; not forced to published count."},
        {"cohort": cohort, "stage": "date_supported_first_report_subset", "N": int(event_exact.sum()), "status": "LOCAL_AGGREGATE", "reason_code": "", "published_reference_N": "", "notes": "Self-reported source month/year available for the first report."},
        {"cohort": cohort, "stage": "interval_censored_first_report_subset", "N": int(event_interval.sum()), "status": "LOCAL_AGGREGATE", "reason_code": "", "published_reference_N": "", "notes": "First report retained with last cancer-free interview to report interview interval."},
        {"cohort": cohort, "stage": "common_site_type_reproduction", "N": "", "status": "NOT_REPRODUCED", "reason_code": "DATA_UNAVAILABLE", "published_reference_N": "", "notes": "No reviewed common HRS/ELSA site/type field with equivalent non-melanoma skin-cancer handling."},
        {"cohort": cohort, "stage": "published_comparator_exact_covariate_and_date_rule", "N": "", "status": "NOT_REPRODUCED", "reason_code": "VERSION_DIFFERENCE", "published_reference_N": PUBLISHED_REFERENCE[cohort], "notes": "The local source/version and operational fields are not assumed identical to the publication's analytic implementation."},
    ]
    return rows


def read_eol_death_keys(raw_root: Path, cohort: str) -> tuple[set[str], dict[str, int]]:
    paths = []
    if cohort == "HRS":
        paths = [
            (raw_root / "HRS" / "06_End_of_Life" / "GH_HRS_EOL_b.dta", ["hhidpn", "raxyear", "raxmonth", "inxt"]),
        ]
    else:
        base = raw_root / "ELSA" / "01_SN5050_Full_Release" / "UKDA-5050-stata" / "stata" / "stata13_se"
        paths = [
            (base / "h_elsa_eol_a2.dta", ["idauniq", "raxyear", "inxt"]),
            (base / "elsa_endoflife_w6archive.dta", ["idauniq", "EiDateY", "EiRRel"]),
            (base / "elsa_endoflife_hcap2_w10.dta", ["idauniq", "eidatey", "wave"]),
            (base / "wave_11_elsa_eol_eul.dta", ["idauniq", "eidatey", "wave"]),
        ]
    all_keys: set[str] = set()
    file_counts: dict[str, int] = {}
    for path, wanted in paths:
        if not path.exists():
            continue
        data = read_stata_selected(path, wanted)
        id_col = "hhidpn" if cohort == "HRS" else "idauniq"
        if id_col not in data.columns:
            continue
        keys = make_hhhidpn_key(data[id_col]) if cohort == "HRS" else normalize_text_key(data[id_col])
        year_cols = [x for x in data.columns if x in {"raxyear", "eidatey", "eidatey"}]
        death = pd.Series(False, index=data.index)
        for name in year_cols:
            death = death | numeric(data[name]).between(1900, 2030)
        selected = set(keys[death].dropna().tolist())
        all_keys |= selected
        file_counts[path.name] = len(selected)
    return all_keys, file_counts


def attrition_rows(res: dict, eol_keys: set[str]) -> list[dict]:
    info = res["info"]
    event = info["event_wave"].notna()
    m1 = event & info["age_ge_65"] & info["pre_cancer_direct_memory_N"].ge(2) & info["l_memory_available"]
    state = pd.Series("status_unknown_or_unobserved", index=info.index, dtype="string")
    state[m1 & info["next_direct_memory"]] = "next_wave_direct_memory_observed"
    state[m1 & ~info["next_direct_memory"] & info["status_next"].isin(KNOWN_DEATH)] = "known_death_core"
    state[m1 & ~info["next_direct_memory"] & ~info["status_next"].isin(KNOWN_DEATH) & info["proxy_next"].ne(PROXY_ZERO) & info["status_next"].isin(OBSERVED[res["cohort"]])] = "proxy_interview"
    state[m1 & ~info["next_direct_memory"] & ~info["status_next"].isin(KNOWN_DEATH) & info["proxy_next"].eq(PROXY_ZERO) & info["status_next"].isin(DIRECT_STATUS[res["cohort"]])] = "direct_interview_memory_missing"
    state[m1 & ~info["next_direct_memory"] & info["status_next"].isin(ORDINARY_NONRESPONSE)] = "ordinary_nonresponse"
    eol_additional = m1 & ~state.isin(["next_wave_direct_memory_observed", "known_death_core"]) & info["event_key"].isin(eol_keys)
    state[eol_additional] = "additional_known_death_EOL"
    counts = state[m1].value_counts().to_dict()
    rows = []
    for metric in [
        "M1_evaluable",
        "next_wave_direct_memory_observed",
        "known_death_core",
        "additional_known_death_EOL",
        "proxy_interview",
        "direct_interview_memory_missing",
        "ordinary_nonresponse",
        "status_unknown_or_unobserved",
    ]:
        key = metric if metric != "M1_evaluable" else "M1_evaluable"
        n = int(m1.sum()) if metric == "M1_evaluable" else int(counts.get(key, 0))
        rows.append(
            {
                "cohort": res["cohort"],
                "metric": metric,
                "N": n,
                "denominator": int(m1.sum()),
                "definition": "Aggregate-only end-of-life/next-wave support classification; mortality-unknown is not survival or non-event.",
                "limitation": "ELSA EOL coverage remains incomplete for states without an EOL record." if res["cohort"] == "ELSA" else "HRS EOL files provide additional evidence but do not guarantee observation of every death.",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        fail(f"Output exists; use --overwrite explicitly: {path}")
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0F aggregate-only audit")
    parser.add_argument("mode", choices=["audit"])
    parser.add_argument("config", nargs="?", default="config.local.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        fail(f"Configuration is missing: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("phase") != "PHASE0_NO_MODEL_TRAINING":
        fail("The local configuration is not the locked no-model Phase 0 configuration.")
    review = config.get("review", {})
    if not review or not all(bool(x) for x in review.values()):
        fail("Phase 0F requires all review flags to be TRUE.")
    raw_root = Path(config.get("raw_root", "Q:/"))
    if not raw_root.exists():
        fail(f"Raw-data directory is missing: {raw_root}")
    project_dir = config_path.parent

    output_names = ["20_WESTRICK_FUNNEL.csv", "22_PREFERRED_PHENOTYPE_FUNNEL.csv", "24_ATTRITION_REASSESSMENT.csv"]
    if not args.overwrite:
        existing = [name for name in output_names if (project_dir / name).exists()]
        if existing:
            fail("Output exists; use --overwrite explicitly: " + ", ".join(existing))

    hrs_dates = read_hrs_cancer_dates(raw_root, list(range(2004, 2020, 2)))
    hrs_core_memory = read_hrs_core_memory(raw_root, [2016, 2018, 2020])
    elsa_dates, elsa_sites = read_elsa_date_and_site_sources(raw_root)
    results = {
        "HRS": prepare_cohort(raw_root, "HRS", hrs_core_memory, hrs_dates, {}, {}),
        "ELSA": prepare_cohort(raw_root, "ELSA", {}, {}, elsa_dates, elsa_sites),
    }

    comparator = []
    preferred = []
    attrition = []
    for cohort in ["HRS", "ELSA"]:
        res = results[cohort]
        comparator.extend(comparator_funnel_rows(res))
        preferred.extend(preferred_funnel_rows(res))
        eol_keys, eol_file_counts = read_eol_death_keys(raw_root, cohort)
        attrition.extend(selection_audit(res).to_dict(orient="records"))
        attrition.extend(attrition_rows(res, eol_keys))
        info = res["info"]
        event = info["event_wave"].notna()
        exact = int(info.loc[event, "timing_status"].eq("TRUE_DATE_SUPPORTED").sum())
        interval = int(info.loc[event, "timing_status"].eq("INTERVAL_CENSORED_DIAGNOSIS").sum())
        sites_present = 0
        for wave, source in res["site_sources"].items():
            rows = info.index[info["event_wave"].eq(wave)]
            if len(rows):
                site_map = source.drop_duplicates("key").set_index("key")["site"]
                sites_present += int(info.loc[rows, "event_key"].map(site_map).between(1, 95).sum())
        print(
            f"PHASE0F|{cohort}|preferred_initial_N={int(event.sum())}|"
            f"date_supported={exact}|interval_censored={interval}|"
            f"site_field_present={sites_present}|eol_union_known_death_N={len(eol_keys)}"
        )
        print(f"EOL_FILES|{cohort}|{json.dumps(eol_file_counts, ensure_ascii=False, sort_keys=True)}")
        for row in preferred_funnel_rows(res):
            print(f"PREFERRED|{row['cohort']}|{row['stage']}|N={row['N']}")

    write_csv(project_dir / "20_WESTRICK_FUNNEL.csv", comparator, args.overwrite)
    write_csv(project_dir / "22_PREFERRED_PHENOTYPE_FUNNEL.csv", preferred, args.overwrite)
    write_csv(project_dir / "24_ATTRITION_REASSESSMENT.csv", attrition, args.overwrite)
    print("PHASE0F_AGGREGATE_AUDIT_COMPLETE")
    print(f"OUTPUT_DIR={project_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit("Use run_pipeline.py; historical CLI is disabled.")
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
