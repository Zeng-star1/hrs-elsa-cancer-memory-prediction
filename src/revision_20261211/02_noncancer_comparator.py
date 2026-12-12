r"""Risk-set matched non-cancer comparator analysis in HRS and ELSA.

Design:
- Exact same baseline cancer-free cohorts (HRS wave 6, ELSA wave 1) and wave grids
  (HRS waves 7-14 -> next wave 8-15; ELSA waves 2-9 -> next wave 3-10).
- Zero look-ahead bias: at candidate pseudo-landmark wave w, a participant is eligible
  as a non-cancer comparator if baseline cancer-free, never reported cancer through wave w,
  direct non-proxy interview with cancre == 0 at wave w, age 65-120, valid direct memory
  at wave w, and >=2 valid dated earlier direct memory assessments strictly before w
  with nonzero time variance.
- 2:1 matching without replacement (each comparator participant contributes at most one
  pseudo-landmark across the study) to landmark-eligible cancer participants on exact
  survey wave w, exact sex, and nearest age within +/-2 years (fixed seed 20261211).
- Reuses exact frozen predictor harmonization (including HRS RAEDUCL and ELSA W3 HEGENH)
  by setting pseudo-landmark wave w identically.
- Runs 4-layer incremental modeling (L0, L1, L2, L3) across OLS (primary, with 1,000-draw
  optimism correction and 2,000-draw cluster/participant bootstrap), Elastic Net, and
  XGBoost in HRS non-cancer -> locked external evaluation in ELSA non-cancer.
- Computes formal cancer vs non-cancer difference-in-increments (Delta_cancer - Delta_noncancer)
  using participant-ID-clustered bootstrap (2,000 resamples) to account for any risk-set
  controls who later reported incident cancer at a subsequent wave.
- Also evaluates cross-application: locking non-cancer HRS models and applying them to
  ELSA cancer participants (and vice versa).

Reads E: strictly read-only; writes all outputs to F:\...\\REVISION_20261211\\results.
"""
from __future__ import annotations

import copy
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge
from xgboost import XGBRegressor

from rev_common import (
    E_RAW,
    LAYER_COLS,
    M1_P,
    METRICS,
    RESULTS_DIR,
    design_matrix,
    eval_metrics,
    fit_predict_ols,
    get_engine,
)

# Import parallel CV workers from script 01
from importlib.machinery import SourceFileLoader

_s01 = SourceFileLoader("s01_mod", str(Path(__file__).resolve().parent / "01_upgraded_ipw_and_e3_ml.py")).load_module()

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def smd_num(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1)))
    return float((np.mean(a) - np.mean(b)) / s) if s > 1e-12 else 0.0


def build_riskset_candidates(engine, cohort: str, cancer_data: dict) -> tuple[pd.DataFrame, dict]:
    """Identify all (idx, wave) person-wave records eligible as non-cancer risk-set comparators."""
    p0, arm = engine.load(26), engine.load(46)
    res = cancer_data["res"]
    df = res["df"]
    waves = res["waves"]
    follow = res["follow"]
    bw = res["baseline_wave"]
    age_col = "agey_e" if cohort == "HRS" else "agey"

    years, months = arm.build_dates(p0, res)
    baseline_cf = res["baseline"]["cancer_free"].to_numpy(dtype=bool)
    sex_arr = pd.to_numeric(p0.column(df, "ragender"), errors="coerce").to_numpy(dtype=float)

    # Pre-extract per-wave arrays for fast vectorized checks
    cancre = {w: pd.to_numeric(p0.column(df, f"r{w}cancre"), errors="coerce").to_numpy(dtype=float) for w in waves}
    direct = {w: res["direct"][w].to_numpy(dtype=bool) for w in waves}
    mem = {w: pd.to_numeric(res["memory"][w], errors="coerce").to_numpy(dtype=float) for w in waves}
    age = {w: pd.to_numeric(p0.column(df, f"r{w}{age_col}"), errors="coerce").to_numpy(dtype=float) for w in waves}
    yr = {w: pd.to_numeric(years[w], errors="coerce").to_numpy(dtype=float) for w in waves}
    mo = {w: pd.to_numeric(months[w], errors="coerce").to_numpy(dtype=float) for w in waves}

    # Dated valid direct memory indicator per wave
    dated_mem = {}
    t_month = {}
    for w in waves:
        ok = np.isfinite(mem[w]) & np.isfinite(yr[w]) & np.isfinite(mo[w]) & (yr[w] >= 1900) & (yr[w] <= 2100) & (mo[w] >= 1) & (mo[w] <= 12)
        dated_mem[w] = ok
        t_month[w] = np.where(ok, 12.0 * yr[w] + mo[w], np.nan)

    # Track ever-positive cancer through each wave (strictly no look-ahead)
    ever_pos = np.zeros(len(df), dtype=bool)
    ever_pos |= (cancre[bw] == 1)

    cand_records = []
    for w in follow:
        ever_pos = ever_pos | (cancre[w] == 1)
        # Eligible at wave w: baseline cancer-free, never positive through w, direct at w, explicit cancre==0 at w,
        # age 65-120 at w, valid memory at w, valid sex in {1,2}
        ok_w = (
            baseline_cf
            & (~ever_pos)
            & direct[w]
            & (cancre[w] == 0)
            & (age[w] >= 65)
            & (age[w] <= 120)
            & np.isfinite(mem[w])
            & np.isin(sex_arr, [1.0, 2.0])
        )
        # Count valid dated prior memory waves strictly before w AND verify positive time variance
        pre_waves = [u for u in waves if bw <= u < w]
        if len(pre_waves) < 2:
            continue
        idx_cand = np.where(ok_w)[0]
        if len(idx_cand) == 0:
            continue
        t_stack = np.column_stack([t_month[u][idx_cand] for u in pre_waves])
        valid_cnt = np.sum(np.isfinite(t_stack), axis=1)
        # Check >=2 dated records AND positive time variance (max - min > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t_min = np.nanmin(t_stack, axis=1)
            t_max = np.nanmax(t_stack, axis=1)
        has_slope = (valid_cnt >= 2) & ((t_max - t_min) > 0)
        keep = idx_cand[has_slope]
        for i in keep:
            cand_records.append(
                {
                    "row_idx": int(df.index[i]),
                    "key": str(df["key"].iloc[i]),
                    "wave": int(w),
                    "sex": float(sex_arr[i]),
                    "age": float(age[w][i]),
                }
            )
    cand_df = pd.DataFrame(cand_records)
    return cand_df, {"years": years, "months": months}


def match_noncancer_controls(cancer_data: dict, cand_df: pd.DataFrame, ratio: int = 2, caliper: float = 2.0, seed: int = 20261211):
    """2:1 risk-set matching without replacement on exact wave, exact sex, nearest age (+/-2 yr)."""
    res = cancer_data["res"]
    df = res["df"]
    info = res["info"]
    elig_mask = cancer_data["eligible"]
    cases = pd.DataFrame(
        {
            "case_idx": df.index[elig_mask].to_numpy(),
            "case_key": df.loc[elig_mask, "key"].astype(str).to_numpy(),
            "wave": info.loc[elig_mask, "event_wave"].to_numpy(dtype=int),
            "sex": pd.to_numeric(df.loc[elig_mask, "ragender"], errors="coerce").to_numpy(dtype=float),
            "age": pd.to_numeric(info.loc[elig_mask, "age_at_L"], errors="coerce").to_numpy(dtype=float),
        }
    )

    rng = np.random.default_rng(seed)
    # Shuffle case order deterministically within wave (later waves first where candidate pool is smaller)
    order_keys = list(range(len(cases)))
    rng.shuffle(order_keys)
    cases["rand_ord"] = order_keys
    cases = cases.sort_values(["wave", "rand_ord"], ascending=[False, True]).reset_index(drop=True)

    # Index candidates by (wave, sex)
    by_ws = {}
    for (w, s), grp in cand_df.groupby(["wave", "sex"]):
        by_ws[(int(w), float(s))] = grp.reset_index(drop=True)

    used_keys: set[str] = set()
    matched_rows = []
    # Do round-robin matching (first match for all cases, then second match for all cases) for balanced ratio
    for r_round in range(1, ratio + 1):
        for row in cases.itertuples(index=False):
            pool = by_ws.get((int(row.wave), float(row.sex)))
            if pool is None or len(pool) == 0:
                continue
            avail = pool[~pool["key"].isin(used_keys)]
            if len(avail) == 0:
                continue
            diffs = np.abs(avail["age"].to_numpy(dtype=float) - float(row.age))
            within = diffs <= caliper
            if not within.any():
                continue
            cand_sub = avail.iloc[np.where(within)[0]].copy()
            cand_sub["age_diff"] = diffs[within]
            # Tie-break deterministically by key
            best = cand_sub.sort_values(["age_diff", "key"]).iloc[0]
            used_keys.add(str(best["key"]))
            matched_rows.append(
                {
                    "row_idx": int(best["row_idx"]),
                    "key": str(best["key"]),
                    "wave": int(row.wave),
                    "matched_case_key": str(row.case_key),
                    "match_round": r_round,
                    "age_diff": float(best["age_diff"]),
                }
            )
    matched_df = pd.DataFrame(matched_rows)
    case_keys = set(cases["case_key"])
    overlap_keys = set(matched_df["key"]) & case_keys
    return matched_df, cases, overlap_keys


def extract_noncancer_matrices(engine, cohort: str, cancer_data: dict, matched_df: pd.DataFrame) -> dict:
    """Reuse exact frozen predictor harmonization on matched non-cancer participants at pseudo-landmark wave w."""
    p0, arm = engine.load(26), engine.load(46)
    res_orig = cancer_data["res"]
    df_orig = res_orig["df"]
    waves = res_orig["waves"]
    bw = res_orig["baseline_wave"]
    age_name = "agey_e" if cohort == "HRS" else "agey"

    # Build a subset res dict containing only the matched non-cancer rows (1 row per unique matched control)
    assert matched_df["row_idx"].is_unique, "Matched non-cancer row_idx must be unique!"
    sub_idx = matched_df["row_idx"].to_numpy()
    sub_waves = pd.Series(matched_df["wave"].to_numpy(dtype=float), index=sub_idx)

    sub_df = df_orig.loc[sub_idx].copy()
    sub_direct = {w: res_orig["direct"][w].loc[sub_idx].copy() for w in waves}
    sub_status = {w: res_orig["status"][w].loc[sub_idx].copy() for w in waves}
    sub_proxy = {w: res_orig["proxy"][w].loc[sub_idx].copy() for w in waves}
    sub_memory = {w: res_orig["memory"][w].loc[sub_idx].copy() for w in waves}

    info = pd.DataFrame(index=sub_idx)
    info["event_wave"] = sub_waves
    info["event_key"] = sub_df["key"]
    info["event_age"] = p0.event_wave_value(sub_df, {w: p0.column(sub_df, f"r{w}{age_name}") for w in waves}, info["event_wave"])
    info["event_memory"] = p0.event_wave_value(sub_df, sub_memory, info["event_wave"])

    pre_count = pd.Series(0, index=sub_idx, dtype="int64")
    for idx in sub_idx:
        ew = int(info.at[idx, "event_wave"])
        cands = [w for w in waves if bw <= w < ew]
        pre_count.at[idx] = sum(pd.notna(sub_memory[w].at[idx]) for w in cands)
    info["pre_cancer_direct_memory_N"] = pre_count
    info["age_ge_65"] = info["event_age"].between(65, 120)
    info["l_memory_available"] = info["event_memory"].notna()
    info["next_wave"] = info["event_wave"] + 1
    info["next_direct"] = False
    info["next_memory"] = np.nan
    for w in waves:
        m = info["next_wave"].eq(w)
        if m.any():
            info.loc[m, "next_direct"] = sub_direct[w].loc[m].to_numpy()
            info.loc[m, "next_memory"] = sub_memory[w].loc[m].to_numpy()
    info["next_direct_memory"] = info["next_direct"] & info["next_memory"].notna()
    info["decline_change"] = info["next_memory"] - info["event_memory"]

    mobility = pd.Series(np.nan, index=sub_idx)
    depression = pd.Series(np.nan, index=sub_idx)
    chronic = pd.Series(np.nan, index=sub_idx)
    for w in waves:
        m = info["event_wave"].eq(w)
        if not m.any():
            continue
        mob_raw = p0.column(sub_df, f"r{w}mobila" if cohort == "HRS" else f"r{w}mobilseva")
        mobility.loc[m] = np.where(mob_raw.loc[m].between(0, 5), (mob_raw.loc[m] > 0).astype(float), np.nan)
        depression.loc[m] = p0.column(sub_df, f"r{w}cesd").loc[m].to_numpy()
        coms = pd.concat([p0.column(sub_df, f"r{w}{x}") for x in ["hibpe", "diabe", "lunge", "hearte", "stroke", "arthre"]], axis=1)
        complete = coms.isin([0, 1]).all(axis=1)
        chronic.loc[m] = coms.sum(axis=1).where(complete).loc[m].to_numpy()

    info["age_at_L"] = info["event_age"]
    info["memory_at_L"] = info["event_memory"]
    info["mobility_at_L"] = mobility
    info["depression_at_L"] = depression
    info["chronic_at_L"] = chronic

    sub_res = {
        "cohort": cohort,
        "df": sub_df,
        "baseline": {k: v.loc[sub_idx].copy() for k, v in res_orig["baseline"].items()},
        "info": info,
        "direct": sub_direct,
        "status": sub_status,
        "proxy": sub_proxy,
        "memory": sub_memory,
        "waves": waves,
        "follow": res_orig["follow"],
        "baseline_wave": bw,
        "date_sources": res_orig["date_sources"],
        "site_sources": res_orig["site_sources"],
    }

    nearest, slope = arm.derive_trajectory_features(p0, sub_res)
    if cohort == "HRS":
        builder = engine.load(78)
        edu = arm.resolve_hrs_education(p0, E_RAW, sub_res)
        srh, available = builder.hrs_self_rated_health(p0, arm, sub_res)
        assert edu["gate"] and available
        pred = builder.predictor_series(p0, sub_res, edu["education"], srh, nearest, slope)
        eligible = info.event_wave.notna() & info.age_ge_65 & info.pre_cancer_direct_memory_N.ge(2) & info.l_memory_available
        observed = eligible & info.next_direct_memory & info.decline_change.notna()
        X = pd.DataFrame({n: pd.to_numeric(pred[n].loc[observed], errors="coerce").to_numpy(dtype=float) for n in M1_P})
        Xall = pd.DataFrame({n: pd.to_numeric(pred[n].loc[eligible], errors="coerce").to_numpy(dtype=float) for n in M1_P})
    else:
        ext = engine.load(90)
        srh, _, _ = ext.resolve_elsa_srh(p0, arm, E_RAW, sub_res)
        eligible = info.event_wave.notna() & info.age_ge_65 & info.pre_cancer_direct_memory_N.ge(2) & info.l_memory_available
        observed = eligible & info.next_direct_memory & info.decline_change.notna()
        raw_age, _, _ = ext.sanitize(pd.to_numeric(info["age_at_L"], errors="coerce"), lo=65, hi=120)
        sex_clean, _, _ = ext.sanitize(pd.to_numeric(p0.column(sub_df, "ragender"), errors="coerce"), allowed={1, 2})
        sex_bin = sex_clean.map({1: 1.0, 2: 0.0})
        edu_clean, _, _ = ext.sanitize(pd.to_numeric(p0.column(sub_df, "raeducl"), errors="coerce"), allowed={1, 2, 3})
        mem_clean, _, _ = ext.sanitize(pd.to_numeric(info["memory_at_L"], errors="coerce"), lo=0, hi=20)
        srh_clean, _, _ = ext.sanitize(srh, allowed={0, 1})
        mob_clean, _, _ = ext.sanitize(ext.event_wave_raw(p0, sub_res, "r{wave}mobilseva"), lo=0, hi=5)
        mob_bin = mob_clean.where(mob_clean.isna(), (mob_clean > 0).astype(float))
        cesd_clean, _, _ = ext.sanitize(ext.event_wave_raw(p0, sub_res, "r{wave}cesd"), lo=0, hi=8)
        chronic_clean, _, _ = ext.sanitize(chronic, lo=0, hi=6)
        near_clean, _, _ = ext.sanitize(nearest, lo=0, hi=20)
        slope_clean, _, _ = ext.sanitize(slope)
        clean = {
            "age_at_L": raw_age,
            "sex": sex_bin,
            "harmonized_education": edu_clean,
            "memory_at_L": mem_clean,
            "self_rated_health_fair_or_worse": srh_clean,
            "mobility_any_difficulty": mob_bin,
            "CESD": cesd_clean,
            "multimorbidity_count": chronic_clean,
            "nearest_pre_cancer_memory": near_clean,
            "pre_cancer_memory_slope": slope_clean,
        }
        X = pd.DataFrame({n: clean[n].loc[observed].to_numpy(dtype=float) for n in M1_P})
        Xall = pd.DataFrame({n: clean[n].loc[eligible].to_numpy(dtype=float) for n in M1_P})

    y = info.loc[observed, "next_memory"].to_numpy(dtype=float)
    obs_keys = sub_df.loc[observed, "key"].astype(str).to_numpy()
    obs_waves = info.loc[observed, "event_wave"].to_numpy(dtype=int)
    assert X["nearest_pre_cancer_memory"].notna().all() and X["pre_cancer_memory_slope"].notna().all()
    return {
        "X": X.reset_index(drop=True),
        "Xall": Xall.reset_index(drop=True),
        "y": y,
        "obs_keys": obs_keys,
        "obs_waves": obs_waves,
        "eligible_N": int(eligible.sum()),
        "observed_N": int(observed.sum()),
        "obs_rate": float(observed.sum() / eligible.sum()),
    }


def ols_optimism_corrected(X_df: pd.DataFrame, y: np.ndarray, seed: int, n_boot: int = 1000) -> dict[str, np.ndarray]:
    """Compute 1,000-bootstrap optimism-corrected metrics for L0, L1, L2, L3."""
    layers = ("L0", "L1", "L2", "L3")
    apparent = {l: eval_metrics(y, fit_predict_ols(X_df, y, X_df, l)) for l in layers}
    opt = {l: np.zeros(5, dtype=float) for l in layers}
    rng = np.random.default_rng(seed)
    n = len(y)
    # Fast vectorized OLS using pre-extracted numeric matrices for L0..L3
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        X_b = X_df.iloc[ix]
        y_b = y[ix]
        for l in layers:
            # Fit on bootstrap sample, predict on bootstrap sample and original sample
            X_tr, X_ev = design_matrix(X_b, X_df, l)
            A_tr = np.column_stack([np.ones(n), X_tr])
            A_ev = np.column_stack([np.ones(n), X_ev])
            beta, *_ = np.linalg.lstsq(A_tr, y_b, rcond=None)
            p_boot = A_tr @ beta
            p_orig = A_ev @ beta
            opt[l] += eval_metrics(y_b, p_boot) - eval_metrics(y, p_orig)
    return {l: apparent[l] - opt[l] / n_boot for l in layers}


def run_ols_nested_cv_oof(X_df: pd.DataFrame, y: np.ndarray, splits: list[dict]) -> dict[str, np.ndarray]:
    """Compute averaged 3x5 repeated-CV out-of-fold predictions for OLS L0..L3 (for fast paired cluster bootstrap)."""
    layers = ("L0", "L1", "L2", "L3")
    n = len(y)
    oof = {}
    for l in layers:
        s = np.zeros(n, dtype=float)
        c = np.zeros(n, dtype=int)
        for sp in splits:
            pred = fit_predict_ols(X_df.iloc[sp["train"]], y[sp["train"]], X_df.iloc[sp["test"]], l)
            s[sp["test"]] += pred
            c[sp["test"]] += 1
        assert (c == 3).all()
        oof[l] = s / c
    return oof


def run_ml_4layer(m79, X_hrs: pd.DataFrame, y_hrs: np.ndarray, X_elsa: pd.DataFrame, family: str):
    """Run 3x5 nested CV for L0..L3 in HRS and produce locked ELSA predictions."""
    splits = m79.outer_splits(len(y_hrs))
    alpha_grid = list(m79.EN_ALPHA_GRID)
    lam_ratios = list(m79.EN_LAMBDA_RATIOS)
    xgb_grid = [dict(p) for p in m79.XGB_GRID]
    cv_seed = int(m79.PHASE2A_CV_SEED)

    hrs_oof = {}
    elsa_pred = {}
    models = {}
    for layer in ("L0", "L1", "L2", "L3"):
        oof_sum = np.zeros(len(y_hrs), dtype=float)
        oof_cnt = np.zeros(len(y_hrs), dtype=int)
        if family == "ElasticNet":
            tasks = [(sp, X_hrs, y_hrs, layer, alpha_grid, lam_ratios, cv_seed) for sp in splits]
            with ProcessPoolExecutor(max_workers=12) as pool:
                out = list(pool.map(_s01._en_outer_fold_worker, tasks))
            sel = []
            for rep, fold, te_idx, pred, amix, rat, brmse in out:
                oof_sum[te_idx] += pred
                oof_cnt[te_idx] += 1
                sel.append((amix, rat, brmse))
            hrs_oof[layer] = oof_sum / oof_cnt
            counts = Counter((a, r) for a, r, _ in sel)
            best_pair = sorted(
                counts.keys(),
                key=lambda k: (-counts[k], np.mean([rm for a, r, rm in sel if (a, r) == k]), k[0], -k[1]),
            )[0]
            pre = _s01._make_en_preprocessor_layer(layer)
            Z_hrs = np.asarray(pre.fit_transform(X_hrs[LAYER_COLS[layer]], y_hrs), dtype=float)
            Z_elsa = np.asarray(pre.transform(X_elsa[LAYER_COLS[layer]]), dtype=float)
            lam = _s01._lambda_max(Z_hrs, y_hrs) * best_pair[1]
            if best_pair[0] == 0.0:
                mdl = Ridge(alpha=float(lam * len(y_hrs)), fit_intercept=True)
                mdl.fit(Z_hrs, y_hrs)
            else:
                mdl = ElasticNet(
                    alpha=float(lam), l1_ratio=float(best_pair[0]), fit_intercept=True,
                    max_iter=100000, tol=1e-6, random_state=cv_seed, selection="cyclic",
                )
                mdl.fit(Z_hrs, y_hrs)
            elsa_pred[layer] = mdl.predict(Z_elsa)
            models[layer] = (pre, mdl)
        else:
            tasks = [(sp, X_hrs, y_hrs, layer, xgb_grid, cv_seed) for sp in splits]
            with ProcessPoolExecutor(max_workers=12) as pool:
                out = list(pool.map(_s01._xgb_outer_fold_worker, tasks))
            sel = []
            for rep, fold, te_idx, pred, params, brmse in out:
                oof_sum[te_idx] += pred
                oof_cnt[te_idx] += 1
                sel.append((tuple(sorted(params.items())), params, brmse))
            hrs_oof[layer] = oof_sum / oof_cnt
            counts = Counter(k for k, _, _ in sel)
            best_key = sorted(
                counts.keys(),
                key=lambda k: (-counts[k], np.mean([rm for kk, _, rm in sel if kk == k])),
            )[0]
            best_params = dict(best_key)
            M_hrs, M_elsa = design_matrix(X_hrs, X_elsa, layer)
            mdl = XGBRegressor(
                **best_params, objective="reg:squarederror", random_state=cv_seed,
                n_jobs=1, verbosity=0, eval_metric="rmse",
            )
            mdl.fit(M_hrs, y_hrs, verbose=False)
            elsa_pred[layer] = mdl.predict(M_elsa)
            models[layer] = best_params
    return hrs_oof, elsa_pred, models


def cluster_bootstrap_diff_in_increments(
    y_c, pred_c_dict, keys_c,
    y_nc, pred_nc_dict, keys_nc,
    B: int = 2000, seed: int = 20261211,
):
    """Participant-ID-clustered bootstrap for (Delta_cancer - Delta_noncancer) across L0..L3."""
    all_keys = np.array(sorted(set(keys_c) | set(keys_nc)))
    # Map each unique participant key to its index in cancer and/or non-cancer arrays
    key_to_c = {k: i for i, k in enumerate(keys_c)}
    key_to_nc = {k: i for i, k in enumerate(keys_nc)}
    c_pos = np.array([key_to_c.get(k, -1) for k in all_keys], dtype=int)
    nc_pos = np.array([key_to_nc.get(k, -1) for k in all_keys], dtype=int)

    layers = ("L0", "L1", "L2", "L3")
    pt_c = {l: eval_metrics(y_c, pred_c_dict[l]) for l in layers}
    pt_nc = {l: eval_metrics(y_nc, pred_nc_dict[l]) for l in layers}

    rng = np.random.default_rng(seed)
    n_u = len(all_keys)
    boot_c = {l: np.empty((B, 5), dtype=float) for l in layers}
    boot_nc = {l: np.empty((B, 5), dtype=float) for l in layers}
    for b in range(B):
        u_ix = rng.integers(0, n_u, size=n_u)
        ci = c_pos[u_ix]
        ci = ci[ci >= 0]
        nci = nc_pos[u_ix]
        nci = nci[nci >= 0]
        for l in layers:
            boot_c[l][b] = eval_metrics(y_c[ci], pred_c_dict[l][ci])
            boot_nc[l][b] = eval_metrics(y_nc[nci], pred_nc_dict[l][nci])

    rows = []
    for l_base, l_exp in (("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L1", "L3")):
        d_c_pt = pt_c[l_exp] - pt_c[l_base]
        d_nc_pt = pt_nc[l_exp] - pt_nc[l_base]
        did_pt = d_c_pt - d_nc_pt
        d_c_b = boot_c[l_exp] - boot_c[l_base]
        d_nc_b = boot_nc[l_exp] - boot_nc[l_base]
        did_b = d_c_b - d_nc_b
        lo_c, hi_c = np.quantile(d_c_b, [0.025, 0.975], axis=0)
        lo_nc, hi_nc = np.quantile(d_nc_b, [0.025, 0.975], axis=0)
        lo_did, hi_did = np.quantile(did_b, [0.025, 0.975], axis=0)
        for k, mname in enumerate(METRICS):
            rows.append(
                {
                    "contrast": f"{l_exp}-{l_base}",
                    "metric": mname,
                    "cancer_diff": float(d_c_pt[k]),
                    "cancer_lo": float(lo_c[k]),
                    "cancer_hi": float(hi_c[k]),
                    "noncancer_diff": float(d_nc_pt[k]),
                    "noncancer_lo": float(lo_nc[k]),
                    "noncancer_hi": float(hi_nc[k]),
                    "did_cancer_minus_noncancer": float(did_pt[k]),
                    "did_lo": float(lo_did[k]),
                    "did_hi": float(hi_did[k]),
                }
            )
    return rows


def main():
    t0 = time.time()
    engine = get_engine()
    m79 = engine.load(79)
    print("[Comparator] Constructing cancer cohorts & risk-set matched non-cancer cohorts...", flush=True)

    cancer = {}
    noncancer = {}
    balance_rows = []
    summary_rows = []

    for cohort in ("HRS", "ELSA"):
        c_data = engine.construct(cohort)
        cancer[cohort] = c_data
        c_df = c_data["res"]["df"]
        c_obs_keys = c_df.loc[c_data["observed"], "key"].astype(str).to_numpy()
        c_data["obs_keys"] = c_obs_keys

        cand_df, _ = build_riskset_candidates(engine, cohort, c_data)
        matched_df, cases_df, overlap_elig = match_noncancer_controls(c_data, cand_df, ratio=2, caliper=2.0, seed=20261211)
        nc_data = extract_noncancer_matrices(engine, cohort, c_data, matched_df)
        noncancer[cohort] = nc_data

        overlap_obs = set(c_obs_keys) & set(nc_data["obs_keys"])
        summary_rows.append(
            {
                "cohort": cohort,
                "cancer_eligible_N": int(c_data["eligible"].sum()),
                "cancer_observed_N": int(len(c_data["y"])),
                "cancer_obs_rate_pct": 100.0 * len(c_data["y"]) / int(c_data["eligible"].sum()),
                "noncancer_candidate_person_waves": int(len(cand_df)),
                "noncancer_candidate_unique_persons": int(cand_df["key"].nunique()),
                "noncancer_matched_eligible_N": int(nc_data["eligible_N"]),
                "noncancer_observed_N": int(nc_data["observed_N"]),
                "noncancer_obs_rate_pct": 100.0 * nc_data["obs_rate"],
                "median_age_diff_yr": float(matched_df["age_diff"].median()),
                "max_age_diff_yr": float(matched_df["age_diff"].max()),
                "riskset_overlap_eligible_keys_N": int(len(overlap_elig)),
                "riskset_overlap_observed_keys_N": int(len(overlap_obs)),
            }
        )
        print(
            f"  {cohort}: Cancer {int(c_data['eligible'].sum())}/{len(c_data['y'])} "
            f"({100*len(c_data['y'])/int(c_data['eligible'].sum()):.1f}%) vs "
            f"Matched Non-Cancer {nc_data['eligible_N']}/{nc_data['observed_N']} "
            f"({100*nc_data['obs_rate']:.1f}%) | obs key overlap={len(overlap_obs)}",
            flush=True,
        )

        # Covariate balance table among outcome-observed participants
        for col in M1_P:
            ca = c_data["X"][col].to_numpy(dtype=float)
            nca = nc_data["X"][col].to_numpy(dtype=float)
            if col == "harmonized_education":
                for lvl in (1, 2, 3):
                    c_bin = (ca == lvl).astype(float)
                    nc_bin = (nca == lvl).astype(float)
                    balance_rows.append(
                        {
                            "cohort": cohort,
                            "feature": f"{col}_lvl{lvl}",
                            "cancer_mean": float(np.nanmean(c_bin)),
                            "cancer_sd": float(np.nanstd(c_bin, ddof=1)),
                            "noncancer_mean": float(np.nanmean(nc_bin)),
                            "noncancer_sd": float(np.nanstd(nc_bin, ddof=1)),
                            "smd_cancer_minus_noncancer": smd_num(c_bin, nc_bin),
                        }
                    )
            else:
                balance_rows.append(
                    {
                        "cohort": cohort,
                        "feature": col,
                        "cancer_mean": float(np.nanmean(ca)),
                        "cancer_sd": float(np.nanstd(ca, ddof=1)),
                        "noncancer_mean": float(np.nanmean(nca)),
                        "noncancer_sd": float(np.nanstd(nca, ddof=1)),
                        "smd_cancer_minus_noncancer": smd_num(ca, nca),
                    }
                )
        # Also outcome next-wave memory
        balance_rows.append(
            {
                "cohort": cohort,
                "feature": "next_wave_memory",
                "cancer_mean": float(np.mean(c_data["y"])),
                "cancer_sd": float(np.std(c_data["y"], ddof=1)),
                "noncancer_mean": float(np.mean(nc_data["y"])),
                "noncancer_sd": float(np.std(nc_data["y"], ddof=1)),
                "smd_cancer_minus_noncancer": smd_num(c_data["y"], nc_data["y"]),
            }
        )

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "NONCANCER_COHORT_SUMMARY.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(balance_rows).to_csv(RESULTS_DIR / "NONCANCER_COVARIATE_BALANCE.csv", index=False, encoding="utf-8-sig")

    # 1. OLS on non-cancer (optimism-corrected internal HRS + locked external ELSA + 3x5 OOF for cluster DID)
    print("[Comparator] Running OLS (optimism-corrected + locked ELSA + cross-application)...", flush=True)
    X_hc, y_hc = cancer["HRS"]["X"].reset_index(drop=True), cancer["HRS"]["y"]
    X_ec, y_ec = cancer["ELSA"]["X"].reset_index(drop=True), cancer["ELSA"]["y"]
    X_hnc, y_hnc = noncancer["HRS"]["X"].reset_index(drop=True), noncancer["HRS"]["y"]
    X_enc, y_enc = noncancer["ELSA"]["X"].reset_index(drop=True), noncancer["ELSA"]["y"]

    nc_ols_opt = ols_optimism_corrected(X_hnc, y_hnc, seed=20261211, n_boot=1000)
    nc_ols_oof = run_ols_nested_cv_oof(X_hnc, y_hnc, m79.outer_splits(len(y_hnc)))
    c_ols_oof = run_ols_nested_cv_oof(X_hc, y_hc, m79.outer_splits(len(y_hc)))

    nc_ols_elsa = {l: fit_predict_ols(X_hnc, y_hnc, X_enc, l) for l in ("L0", "L1", "L2", "L3")}
    c_ols_elsa = {l: fit_predict_ols(X_hc, y_hc, X_ec, l) for l in ("L0", "L1", "L2", "L3")}

    # Cross-application: apply HRS non-cancer OLS model to ELSA cancer cohort, and HRS cancer OLS model to ELSA non-cancer!
    cross_rows = []
    for direction, X_tr, y_tr, X_te, y_te in [
        ("HRS_noncancer_to_ELSA_cancer", X_hnc, y_hnc, X_ec, y_ec),
        ("HRS_cancer_to_ELSA_cancer", X_hc, y_hc, X_ec, y_ec),
        ("HRS_cancer_to_ELSA_noncancer", X_hc, y_hc, X_enc, y_enc),
        ("HRS_noncancer_to_ELSA_noncancer", X_hnc, y_hnc, X_enc, y_enc),
    ]:
        preds = {l: fit_predict_ols(X_tr, y_tr, X_te, l) for l in ("L0", "L1", "L2", "L3")}
        rng = np.random.default_rng(20261011)
        ix_all = rng.integers(0, len(y_te), size=(2000, len(y_te)))
        draws = {l: np.array([eval_metrics(y_te[ix], preds[l][ix]) for ix in ix_all]) for l in ("L0", "L1", "L2", "L3")}
        for l in ("L0", "L1", "L2", "L3"):
            pt = eval_metrics(y_te, preds[l])
            lo, hi = np.quantile(draws[l], [0.025, 0.975], axis=0)
            for k, mname in enumerate(METRICS):
                cross_rows.append(
                    {
                        "direction": direction,
                        "N": len(y_te),
                        "layer": l,
                        "metric": mname,
                        "estimate": float(pt[k]),
                        "lower": float(lo[k]),
                        "upper": float(hi[k]),
                    }
                )
    pd.DataFrame(cross_rows).to_csv(RESULTS_DIR / "CROSS_POPULATION_APPLICATION_OLS.csv", index=False, encoding="utf-8-sig")

    # Save OLS optimism-corrected internal point estimates for non-cancer
    opt_rows = []
    for l in ("L0", "L1", "L2", "L3"):
        for k, mname in enumerate(METRICS):
            opt_rows.append({"cohort": "HRS_noncancer", "N": len(y_hnc), "family": "OLS_opt_corr", "layer": l, "metric": mname, "estimate": float(nc_ols_opt[l][k])})
    pd.DataFrame(opt_rows).to_csv(RESULTS_DIR / "NONCANCER_HRS_OLS_OPTIMISM_CORRECTED.csv", index=False, encoding="utf-8-sig")

    # 2. Elastic Net and XGBoost on non-cancer (4 layers)
    print(f"[Comparator] Running ElasticNet & XGBoost on HRS non-cancer (n={len(y_hnc)}) -> ELSA non-cancer (n={len(y_enc)})...", flush=True)
    nc_en_oof, nc_en_elsa, _ = run_ml_4layer(m79, X_hnc, y_hnc, X_enc, "ElasticNet")
    print(f"  Non-cancer ElasticNet complete ({time.time() - t0:.1f}s)", flush=True)
    nc_xgb_oof, nc_xgb_elsa, _ = run_ml_4layer(m79, X_hnc, y_hnc, X_enc, "XGBoost")
    print(f"  Non-cancer XGBoost complete ({time.time() - t0:.1f}s)", flush=True)

    # Also get cancer ElasticNet & XGBoost 4-layer OOF and ELSA predictions (fast via parallel workers) for exact cluster DID!
    print("[Comparator] Getting cancer 4-layer EN/XGB predictions for cluster DID...", flush=True)
    c_en_oof, c_en_elsa, _ = run_ml_4layer(m79, X_hc, y_hc, X_ec, "ElasticNet")
    c_xgb_oof, c_xgb_elsa, _ = run_ml_4layer(m79, X_hc, y_hc, X_ec, "XGBoost")

    # 3. Formal cluster-bootstrap paired results & difference-in-increments (Cancer vs Non-Cancer)
    did_rows = []
    nc_paired_rows = []
    nc_abs_rows = []

    fam_preds = {
        "OLS": (c_ols_oof, c_ols_elsa, nc_ols_oof, nc_ols_elsa),
        "ElasticNet": (c_en_oof, c_en_elsa, nc_en_oof, nc_en_elsa),
        "XGBoost": (c_xgb_oof, c_xgb_elsa, nc_xgb_oof, nc_xgb_elsa),
    }

    for fam, (ch, ce, nch, nce) in fam_preds.items():
        # Non-cancer absolute & paired internal/external
        for cohort, yv, pdict, B_cnt, seed in [
            ("HRS_noncancer", y_hnc, nch, 2000, 20261211),
            ("ELSA_noncancer", y_enc, nce, 2000, 20261011),
        ]:
            pts = {l: eval_metrics(yv, pdict[l]) for l in ("L0", "L1", "L2", "L3")}
            rng = np.random.default_rng(seed)
            ix_all = rng.integers(0, len(yv), size=(B_cnt, len(yv)))
            draws = {l: np.array([eval_metrics(yv[ix], pdict[l][ix]) for ix in ix_all]) for l in ("L0", "L1", "L2", "L3")}
            for l in ("L0", "L1", "L2", "L3"):
                lo, hi = np.quantile(draws[l], [0.025, 0.975], axis=0)
                for k, mname in enumerate(METRICS):
                    nc_abs_rows.append(
                        {"cohort": cohort, "N": len(yv), "family": fam, "layer": l, "metric": mname,
                         "estimate": float(pts[l][k]), "lower": float(lo[k]), "upper": float(hi[k])}
                    )
            for lb, le in (("L0", "L1"), ("L1", "L2"), ("L2", "L3"), ("L1", "L3")):
                dd = draws[le] - draws[lb]
                lo, hi = np.quantile(dd, [0.025, 0.975], axis=0)
                for k, mname in enumerate(METRICS):
                    nc_paired_rows.append(
                        {"cohort": cohort, "N": len(yv), "family": fam, "contrast": f"{le}-{lb}", "metric": mname,
                         "base": float(pts[lb][k]), "expanded": float(pts[le][k]),
                         "difference": float(pts[le][k] - pts[lb][k]), "lower": float(lo[k]), "upper": float(hi[k])}
                    )

        # Formal Cancer vs Non-Cancer difference-in-increments (participant-ID-clustered bootstrap)
        for cohort, yc, pc, kc, ync, pnc, knc in [
            ("HRS", y_hc, ch, cancer["HRS"]["obs_keys"], y_hnc, nch, noncancer["HRS"]["obs_keys"]),
            ("ELSA", y_ec, ce, cancer["ELSA"]["obs_keys"], y_enc, nce, noncancer["ELSA"]["obs_keys"]),
        ]:
            sub = cluster_bootstrap_diff_in_increments(yc, pc, kc, ync, pnc, knc, B=2000, seed=20261211)
            for r in sub:
                r["cohort"] = cohort
                r["family"] = fam
                did_rows.append(r)

    pd.DataFrame(nc_abs_rows).to_csv(RESULTS_DIR / "NONCANCER_ABSOLUTE_RESULTS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(nc_paired_rows).to_csv(RESULTS_DIR / "NONCANCER_PAIRED_RESULTS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(did_rows).to_csv(RESULTS_DIR / "CANCER_VS_NONCANCER_DID.csv", index=False, encoding="utf-8-sig")
    print(f"[Comparator] ALL COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
