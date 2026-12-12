r"""Upgraded IPW sensitivity analysis (M0 vs L3-augmented weights with 2,000 bootstrap CIs)
and E3 expanded-cohort (>=1 prior assessment) Elastic Net & XGBoost modeling.

Reads E: strictly read-only; writes all outputs to F:\...\\REVISION_20261211\\results.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from rev_common import (
    BIN_COLS,
    CONT_COLS,
    E_RAW,
    LAYER_COLS,
    M0_P,
    M1_P,
    METRICS,
    RESULTS_DIR,
    design_matrix,
    eval_metrics,
    fit_predict_ols,
    get_engine,
    weighted_metrics,
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def build_elsa_eligible_Xall(engine, elsa_data: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract all 10 L3 predictors for all 643 eligible ELSA participants (matching 90_*.py)."""
    p0, arm, ext = engine.load(26), engine.load(46), engine.load(90)
    elsa = elsa_data["res"]
    info = elsa["info"]
    eligible = elsa_data["eligible"]
    observed = elsa_data["observed"]
    idx = info.index[eligible]

    srh, _, _ = ext.resolve_elsa_srh(p0, arm, E_RAW, elsa)
    nearest, slope = arm.derive_trajectory_features(p0, elsa)

    raw_age = pd.to_numeric(info["age_at_L"], errors="coerce")
    age_clean, _, _ = ext.sanitize(raw_age, lo=65, hi=120)
    raw_sex = pd.to_numeric(p0.column(elsa["df"], "ragender"), errors="coerce")
    sex_clean, _, _ = ext.sanitize(raw_sex, allowed={1, 2})
    sex_bin = sex_clean.map({1: 1.0, 2: 0.0})
    raw_edu = pd.to_numeric(p0.column(elsa["df"], "raeducl"), errors="coerce")
    edu_clean, _, _ = ext.sanitize(raw_edu, allowed={1, 2, 3})
    raw_mem = pd.to_numeric(info["memory_at_L"], errors="coerce")
    mem_clean, _, _ = ext.sanitize(raw_mem, lo=0, hi=20)
    srh_clean, _, _ = ext.sanitize(srh, allowed={0, 1})
    raw_mob = ext.event_wave_raw(p0, elsa, "r{wave}mobilseva")
    mob_clean, _, _ = ext.sanitize(raw_mob, lo=0, hi=5)
    mob_bin = mob_clean.where(mob_clean.isna(), (mob_clean > 0).astype(float))
    raw_cesd = ext.event_wave_raw(p0, elsa, "r{wave}cesd")
    cesd_clean, _, _ = ext.sanitize(raw_cesd, lo=0, hi=8)

    chronic = pd.Series(np.nan, index=elsa["df"].index, dtype="float64")
    for wave in elsa["waves"]:
        mask = info["event_wave"].eq(wave)
        if not mask.any():
            continue
        comps = pd.concat(
            [p0.column(elsa["df"], f"r{wave}{n}") for n in ["hibpe", "diabe", "lunge", "hearte", "stroke", "arthre"]],
            axis=1,
        ).apply(pd.to_numeric, errors="coerce")
        complete = comps.isin([0, 1]).all(axis=1)
        chronic.loc[mask] = comps.sum(axis=1).where(complete).loc[mask]
    chronic_clean, _, _ = ext.sanitize(chronic, lo=0, hi=6)
    near_clean, _, _ = ext.sanitize(nearest, lo=0, hi=20)
    slope_clean, _, _ = ext.sanitize(slope)

    clean = {
        "age_at_L": age_clean,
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
    Xall = pd.DataFrame({k: clean[k].loc[idx].to_numpy(dtype=float) for k in M1_P})
    R = observed.loc[eligible].to_numpy(dtype=int)
    y_obs = info.loc[observed, "next_memory"].to_numpy(dtype=float)

    # Exact parity check against frozen observed ELSA matrix
    np.testing.assert_allclose(
        Xall.loc[R == 1].to_numpy(dtype=float),
        elsa_data["X"].to_numpy(dtype=float),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    np.testing.assert_array_equal(y_obs, elsa_data["y"])
    return Xall, R, y_obs


def fit_ipw_weights(Xall_df: pd.DataFrame, R: np.ndarray, spec: str) -> tuple[dict[str, np.ndarray], float]:
    """Fit logistic observation model (spec in {'L1','L3'}) and return normalized weights for R==1."""
    X_mat, _ = design_matrix(Xall_df, Xall_df, spec)
    # Standardize columns for numerical stability of unpenalized logistic regression
    mu = X_mat.mean(axis=0)
    sd = X_mat.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X_mat - mu) / sd
    clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    clf.fit(Z, R)
    p = np.clip(clf.predict_proba(Z)[:, 1], 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(R, p))
    p_obs = p[R == 1]
    raw = 1.0 / p_obs
    uncapped = raw / np.mean(raw)
    q1, q99 = np.percentile(uncapped, [1, 99])
    q5, q95 = np.percentile(uncapped, [5, 95])
    cap_1_99 = np.clip(uncapped, q1, q99)
    cap_1_99 = cap_1_99 / np.mean(cap_1_99)
    cap_5_95 = np.clip(uncapped, q5, q95)
    cap_5_95 = cap_5_95 / np.mean(cap_5_95)
    return {"uncapped": uncapped, "cap_1_99": cap_1_99, "cap_5_95": cap_5_95}, auc


def run_upgraded_ipw(engine):
    """Run upgraded IPW (M0/L1 vs History-augmented L3) with 2,000 eligible-cohort bootstrap CIs."""
    t0 = time.time()
    print("[Part 1] Running upgraded IPW sensitivity with 2,000 bootstrap CIs...", flush=True)
    hrs = engine.construct("HRS")
    elsa = engine.construct("ELSA")

    elsa_Xall, elsa_R, elsa_y = build_elsa_eligible_Xall(engine, elsa)
    hrs_Xall, hrs_R, hrs_y = hrs["Xall"].reset_index(drop=True), hrs["R"], hrs["y"]

    # Locked OLS predictions on ELSA for L0, L1, L2, L3
    ols_elsa_preds = {
        layer: fit_predict_ols(hrs["X"], hrs["y"], elsa["X"], layer) for layer in ("L0", "L1", "L2", "L3")
    }
    # Verify exact agreement with frozen locked A0/A1, B0/B1, C0/C1
    from continuous_predictions import locked_models, predict as locked_predict

    frozen = locked_models()
    f_preds = locked_predict(frozen, elsa["X"])
    np.testing.assert_allclose(ols_elsa_preds["L1"], f_preds["A0"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ols_elsa_preds["L3"], f_preds["A1"], rtol=1e-9, atol=1e-9)

    # Map observed predictions back to full eligible array (length 643; NaN where R==0)
    obs_idx_elsa = np.where(elsa_R == 1)[0]
    y_full = np.full(len(elsa_R), np.nan)
    y_full[obs_idx_elsa] = elsa_y

    pred_sets = {
        "OLS": ols_elsa_preds,
        "ElasticNet": {"L1": f_preds["B0"], "L3": f_preds["B1"]},
        "XGBoost": {"L1": f_preds["C0"], "L3": f_preds["C1"]},
    }
    pred_full = {}
    for fam, d in pred_sets.items():
        pred_full[fam] = {}
        for lyr, arr in d.items():
            v = np.full(len(elsa_R), np.nan)
            v[obs_idx_elsa] = arr
            pred_full[fam][lyr] = v

    # Weight diagnostics for both HRS and ELSA under L1 (original M0) and L3 (history-augmented)
    diag_rows = []
    for cohort, Xall, R in [("HRS", hrs_Xall, hrs_R), ("ELSA", elsa_Xall, elsa_R)]:
        for spec in ("L1", "L3"):
            schemes, auc = fit_ipw_weights(Xall, R, spec)
            for scheme_name, w in schemes.items():
                ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
                diag_rows.append(
                    {
                        "cohort": cohort,
                        "ipw_spec": spec,
                        "selection_c_stat": auc,
                        "eligible_N": int(len(R)),
                        "observed_N": int(R.sum()),
                        "weight_scheme": scheme_name,
                        "ess": ess,
                        "ess_pct_of_obs": 100.0 * ess / int(R.sum()),
                        "w_min": float(np.min(w)),
                        "w_p01": float(np.percentile(w, 1)),
                        "w_median": float(np.median(w)),
                        "w_p99": float(np.percentile(w, 99)),
                        "w_max": float(np.max(w)),
                    }
                )
    pd.DataFrame(diag_rows).to_csv(RESULTS_DIR / "IPW_UPGRADED_WEIGHT_DIAGNOSTICS.csv", index=False, encoding="utf-8-sig")

    # Point estimates + 2,000 paired bootstrap CIs (resampling eligible ELSA cohort n=643 and refitting IPW model!)
    rng = np.random.default_rng(20261211)
    B = 2000
    n_elig = len(elsa_R)
    boot_indices = rng.integers(0, n_elig, size=(B, n_elig))

    # Precompute ELSA numeric design matrices once per spec for ultra-fast IRLS / LogisticRegression refitting
    # Wait: inside each bootstrap, imputation median/mode is computed on the resampled eligible sample
    # Pre-extract numpy arrays for fast imputation + standardization
    def fit_weights_boot(df_all: pd.DataFrame, R_all: np.ndarray, spec: str, ix: np.ndarray):
        sub_df = df_all.iloc[ix]
        sub_R = R_all[ix]
        schemes, _ = fit_ipw_weights(sub_df, sub_R, spec)
        return schemes, sub_R

    # Precompute bootstrap weights for L1 and L3 specs (2,000 resamples each)
    boot_weights = {"L1": {s: [] for s in ("uncapped", "cap_1_99", "cap_5_95")},
                    "L3": {s: [] for s in ("uncapped", "cap_1_99", "cap_5_95")}}
    boot_obs_ix = []
    for b in range(B):
        ix = boot_indices[b]
        sub_R = elsa_R[ix]
        obs_ix = ix[sub_R == 1]
        boot_obs_ix.append(obs_ix)
        sub_df = elsa_Xall.iloc[ix]
        for spec in ("L1", "L3"):
            schemes, _ = fit_ipw_weights(sub_df, sub_R, spec)
            for s in ("uncapped", "cap_1_99", "cap_5_95"):
                boot_weights[spec][s].append(schemes[s])
        if (b + 1) % 500 == 0:
            print(f"  IPW bootstrap weights refit: {b + 1}/{B} ({time.time() - t0:.1f}s)", flush=True)

    # Point weights on original ELSA eligible cohort
    point_weights = {spec: fit_ipw_weights(elsa_Xall, elsa_R, spec)[0] for spec in ("L1", "L3")}

    contrasts_by_fam = {
        "OLS": [("L1", "L0"), ("L2", "L1"), ("L3", "L2"), ("L3", "L1")],
        "ElasticNet": [("L3", "L1")],
        "XGBoost": [("L3", "L1")],
    }
    rows = []
    for spec in ("L1", "L3"):
        for scheme in ("uncapped", "cap_1_99", "cap_5_95"):
            w_pt = point_weights[spec][scheme]
            for fam, contrasts in contrasts_by_fam.items():
                layers = sorted({x for pair in contrasts for x in pair})
                pt_m = {l: weighted_metrics(elsa_y, pred_sets[fam][l], w_pt) for l in layers}
                boot_m = {l: np.empty((B, 5), dtype=float) for l in layers}
                for b in range(B):
                    oix = boot_obs_ix[b]
                    yb = y_full[oix]
                    wb = boot_weights[spec][scheme][b]
                    for l in layers:
                        boot_m[l][b] = weighted_metrics(yb, pred_full[fam][l][oix], wb)
                for l_exp, l_base in contrasts:
                    diff_draws = boot_m[l_exp] - boot_m[l_base]
                    lo = np.quantile(diff_draws, 0.025, axis=0)
                    hi = np.quantile(diff_draws, 0.975, axis=0)
                    for k, mname in enumerate(METRICS):
                        rows.append(
                            {
                                "cohort": "ELSA",
                                "ipw_spec": spec,
                                "weight_scheme": scheme,
                                "family": fam,
                                "contrast": f"{l_exp}-{l_base}",
                                "metric": mname,
                                "base": float(pt_m[l_base][k]),
                                "expanded": float(pt_m[l_exp][k]),
                                "difference": float(pt_m[l_exp][k] - pt_m[l_base][k]),
                                "lower": float(lo[k]),
                                "upper": float(hi[k]),
                            }
                        )

    out_path = RESULTS_DIR / "IPW_UPGRADED_ELSA_PAIRED_CIS.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[Part 1] Complete in {time.time() - t0:.1f}s -> {out_path}", flush=True)


# ----- Part 2: E3 Elastic Net & XGBoost (parallelized across outer folds) -----

def _make_en_preprocessor_layer(layer: str):
    if layer == "L0":
        return ColumnTransformer(
            [("continuous", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["memory_at_L"])],
            verbose_feature_names_out=False,
        )
    return ColumnTransformer(
        [
            ("continuous", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), CONT_COLS[layer]),
            ("binary", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("scaler", StandardScaler())]), BIN_COLS),
            (
                "education",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(categories=[[1.0, 2.0, 3.0]], drop="first", sparse_output=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["harmonized_education"],
            ),
        ],
        verbose_feature_names_out=False,
    )


def _lambda_max(Z: np.ndarray, y: np.ndarray) -> float:
    yc = y - np.mean(y)
    return float(max(np.max(np.abs(Z.T @ yc)) / len(y), 1e-6))


def _en_outer_fold_worker(args):
    split, X_df, y, layer, alpha_grid, lam_ratios, cv_seed = args
    from sklearn.model_selection import KFold

    cols = LAYER_COLS[layer]
    tr_idx, te_idx = split["train"], split["test"]
    X_tr, y_tr = X_df.iloc[tr_idx][cols], y[tr_idx]
    X_te = X_df.iloc[te_idx][cols]

    inner_seed = cv_seed + 1000 * split["repeat"] + split["fold"]
    inner_kf = KFold(n_splits=5, shuffle=True, random_state=inner_seed)
    inner_folds = list(inner_kf.split(np.arange(len(tr_idx))))

    # Precompute inner transformed arrays once per inner fold for huge speed & exact numerical parity
    inner_pre = []
    for itr, iva in inner_folds:
        pre = _make_en_preprocessor_layer(layer)
        Z_itr = np.asarray(pre.fit_transform(X_tr.iloc[itr], y_tr[itr]), dtype=float)
        Z_iva = np.asarray(pre.transform(X_tr.iloc[iva]), dtype=float)
        lmax = _lambda_max(Z_itr, y_tr[itr])
        inner_pre.append((Z_itr, y_tr[itr], Z_iva, y_tr[iva], lmax))

    best_rmse = float("inf")
    best_pair = None
    # Tie-break matching 79_*.py: smallest RMSE, then smaller alpha_mix, then larger lambda_ratio
    for alpha_mix in alpha_grid:
        for ratio in lam_ratios:
            rmses = []
            for f_i, (Z_itr, y_itr, Z_iva, y_iva, lmax) in enumerate(inner_pre):
                lam = lmax * ratio
                if alpha_mix == 0.0:
                    # Ridge closed-form equivalent to sklearn ElasticNet(l1_ratio=0) (exact match via Ridge)
                    from sklearn.linear_model import Ridge

                    mdl = Ridge(alpha=float(lam * len(y_itr)), fit_intercept=True)
                    mdl.fit(Z_itr, y_itr)
                    pred = mdl.predict(Z_iva)
                else:
                    mdl = ElasticNet(
                        alpha=float(lam),
                        l1_ratio=float(alpha_mix),
                        fit_intercept=True,
                        max_iter=100000,
                        tol=1e-6,
                        random_state=cv_seed,
                        selection="cyclic",
                    )
                    mdl.fit(Z_itr, y_itr)
                    pred = mdl.predict(Z_iva)
                rmses.append(float(np.sqrt(np.mean((y_iva - pred) ** 2))))
            mean_rmse = float(np.mean(rmses))
            if mean_rmse < best_rmse - 1e-12:
                best_rmse = mean_rmse
                best_pair = (float(alpha_mix), float(ratio))

    # Refit on full outer training fold
    alpha_mix, ratio = best_pair
    pre = _make_en_preprocessor_layer(layer)
    Z_tr = np.asarray(pre.fit_transform(X_tr, y_tr), dtype=float)
    Z_te = np.asarray(pre.transform(X_te), dtype=float)
    lam = _lambda_max(Z_tr, y_tr) * ratio
    if alpha_mix == 0.0:
        from sklearn.linear_model import Ridge

        mdl = Ridge(alpha=float(lam * len(y_tr)), fit_intercept=True)
        mdl.fit(Z_tr, y_tr)
    else:
        mdl = ElasticNet(
            alpha=float(lam),
            l1_ratio=float(alpha_mix),
            fit_intercept=True,
            max_iter=100000,
            tol=1e-6,
            random_state=cv_seed,
            selection="cyclic",
        )
        mdl.fit(Z_tr, y_tr)
    oof_pred = mdl.predict(Z_te)
    return split["repeat"], split["fold"], te_idx, oof_pred, alpha_mix, ratio, best_rmse


def _xgb_outer_fold_worker(args):
    split, X_df, y, layer, xgb_grid, cv_seed = args
    from sklearn.model_selection import KFold

    tr_idx, te_idx = split["train"], split["test"]
    X_tr_df, y_tr = X_df.iloc[tr_idx], y[tr_idx]
    X_te_df = X_df.iloc[te_idx]

    inner_seed = cv_seed + 1000 * split["repeat"] + split["fold"]
    inner_kf = KFold(n_splits=5, shuffle=True, random_state=inner_seed)
    inner_folds = list(inner_kf.split(np.arange(len(tr_idx))))

    inner_mats = []
    for itr, iva in inner_folds:
        M_itr, M_iva = design_matrix(X_tr_df.iloc[itr], X_tr_df.iloc[iva], layer)
        inner_mats.append((M_itr, y_tr[itr], M_iva, y_tr[iva]))

    def tie_key(p):
        return (int(p["max_depth"]), int(p["n_estimators"]), -int(p["min_child_weight"]),
                float(p["learning_rate"]), float(p["subsample"]), float(p["colsample_bytree"]))

    best_rmse = float("inf")
    best_params = None
    for params in xgb_grid:
        rmses = []
        for M_itr, y_itr, M_iva, y_iva in inner_mats:
            mdl = XGBRegressor(
                **params,
                objective="reg:squarederror",
                random_state=cv_seed,
                n_jobs=1,
                verbosity=0,
                eval_metric="rmse",
            )
            mdl.fit(M_itr, y_itr, verbose=False)
            pred = mdl.predict(M_iva)
            rmses.append(float(np.sqrt(np.mean((y_iva - pred) ** 2))))
        mean_rmse = float(np.mean(rmses))
        if (mean_rmse < best_rmse - 1e-12) or (
            abs(mean_rmse - best_rmse) <= 1e-12 and (best_params is None or tie_key(params) < tie_key(best_params))
        ):
            best_rmse = mean_rmse
            best_params = dict(params)

    M_tr, M_te = design_matrix(X_tr_df, X_te_df, layer)
    mdl = XGBRegressor(
        **best_params,
        objective="reg:squarederror",
        random_state=cv_seed,
        n_jobs=1,
        verbosity=0,
        eval_metric="rmse",
    )
    mdl.fit(M_tr, y_tr, verbose=False)
    oof_pred = mdl.predict(M_te)
    return split["repeat"], split["fold"], te_idx, oof_pred, best_params, best_rmse


def run_e3_ml(engine):
    """Run Elastic Net and XGBoost on E3 (>=1 prior record: HRS n=1,140 -> ELSA n=527) for L0, L1, L2."""
    from collections import Counter
    from expanded_data import expanded

    t0 = time.time()
    print("[Part 2] Running E3 Elastic Net & XGBoost (HRS n=1,140 -> ELSA n=527)...", flush=True)
    m79 = engine.load(79)
    h = expanded(engine, "HRS")
    e = expanded(engine, "ELSA")
    X_hrs, y_hrs = h["X"].reset_index(drop=True), h["y"]
    X_elsa, y_elsa = e["X"].reset_index(drop=True), e["y"]
    splits = m79.outer_splits(len(y_hrs))
    alpha_grid = list(m79.EN_ALPHA_GRID)
    lam_ratios = list(m79.EN_LAMBDA_RATIOS)
    xgb_grid = [dict(p) for p in m79.XGB_GRID]
    cv_seed = int(m79.PHASE2A_CV_SEED)

    paired_rows = []
    abs_rows = []

    for family in ("ElasticNet", "XGBoost"):
        t_fam = time.time()
        hrs_oof = {}
        elsa_pred = {}
        chosen_summary = {}

        for layer in ("L0", "L1", "L2"):
            oof_sum = np.zeros(len(y_hrs), dtype=float)
            oof_cnt = np.zeros(len(y_hrs), dtype=int)

            if family == "ElasticNet":
                tasks = [(sp, X_hrs, y_hrs, layer, alpha_grid, lam_ratios, cv_seed) for sp in splits]
                with ProcessPoolExecutor(max_workers=8) as pool:
                    out = list(pool.map(_en_outer_fold_worker, tasks))
                selected = []
                for rep, fold, te_idx, pred, amix, rat, brmse in out:
                    oof_sum[te_idx] += pred
                    oof_cnt[te_idx] += 1
                    selected.append((amix, rat, brmse))
                assert (oof_cnt == 3).all()
                hrs_oof[layer] = oof_sum / oof_cnt
                # Modal hyperparameter pair across 15 outer folds (tie-break by lowest mean inner RMSE)
                counts = Counter((a, r) for a, r, _ in selected)
                best_pair = sorted(
                    counts.keys(),
                    key=lambda k: (-counts[k], np.mean([rm for a, r, rm in selected if (a, r) == k]), k[0], -k[1]),
                )[0]
                chosen_summary[layer] = f"l1_ratio={best_pair[0]}, ratio={best_pair[1]:.5g}"
                pre = _make_en_preprocessor_layer(layer)
                Z_hrs = np.asarray(pre.fit_transform(X_hrs[LAYER_COLS[layer]], y_hrs), dtype=float)
                Z_elsa = np.asarray(pre.transform(X_elsa[LAYER_COLS[layer]]), dtype=float)
                lam = _lambda_max(Z_hrs, y_hrs) * best_pair[1]
                if best_pair[0] == 0.0:
                    from sklearn.linear_model import Ridge

                    mdl = Ridge(alpha=float(lam * len(y_hrs)), fit_intercept=True)
                    mdl.fit(Z_hrs, y_hrs)
                else:
                    mdl = ElasticNet(
                        alpha=float(lam),
                        l1_ratio=float(best_pair[0]),
                        fit_intercept=True,
                        max_iter=100000,
                        tol=1e-6,
                        random_state=cv_seed,
                        selection="cyclic",
                    )
                    mdl.fit(Z_hrs, y_hrs)
                elsa_pred[layer] = mdl.predict(Z_elsa)
            else:
                tasks = [(sp, X_hrs, y_hrs, layer, xgb_grid, cv_seed) for sp in splits]
                with ProcessPoolExecutor(max_workers=8) as pool:
                    out = list(pool.map(_xgb_outer_fold_worker, tasks))
                selected = []
                for rep, fold, te_idx, pred, params, brmse in out:
                    oof_sum[te_idx] += pred
                    oof_cnt[te_idx] += 1
                    key = tuple(sorted(params.items()))
                    selected.append((key, params, brmse))
                assert (oof_cnt == 3).all()
                hrs_oof[layer] = oof_sum / oof_cnt
                counts = Counter(k for k, _, _ in selected)
                best_key = sorted(
                    counts.keys(),
                    key=lambda k: (-counts[k], np.mean([rm for kk, _, rm in selected if kk == k])),
                )[0]
                best_params = dict(best_key)
                chosen_summary[layer] = str(best_params)
                M_hrs, M_elsa = design_matrix(X_hrs, X_elsa, layer)
                mdl = XGBRegressor(
                    **best_params,
                    objective="reg:squarederror",
                    random_state=cv_seed,
                    n_jobs=1,
                    verbosity=0,
                    eval_metric="rmse",
                )
                mdl.fit(M_hrs, y_hrs, verbose=False)
                elsa_pred[layer] = mdl.predict(M_elsa)
            print(f"  E3 {family} {layer} done ({time.time() - t_fam:.1f}s) | {chosen_summary[layer]}", flush=True)

        # Paired bootstrap CIs: HRS 1,000 resamples on averaged OOF; ELSA 2,000 resamples on fixed HRS model
        for cohort, outcome, preds, B_cnt, seed in [
            ("HRS", y_hrs, hrs_oof, 1000, 20261013 + (10 if family == "ElasticNet" else 20)),
            ("ELSA", y_elsa, elsa_pred, 2000, 20261011),
        ]:
            pts = {l: eval_metrics(outcome, preds[l]) for l in ("L0", "L1", "L2")}
            rng = np.random.default_rng(seed)
            ix_all = rng.integers(0, len(outcome), size=(B_cnt, len(outcome)))
            draws = {
                l: np.array([eval_metrics(outcome[ix], preds[l][ix]) for ix in ix_all]) for l in ("L0", "L1", "L2")
            }
            for l in ("L0", "L1", "L2"):
                lo = np.quantile(draws[l], 0.025, axis=0)
                hi = np.quantile(draws[l], 0.975, axis=0)
                for k, mname in enumerate(METRICS):
                    abs_rows.append(
                        {
                            "cohort": cohort,
                            "N": len(outcome),
                            "family": family,
                            "layer": l,
                            "metric": mname,
                            "estimate": float(pts[l][k]),
                            "lower": float(lo[k]),
                            "upper": float(hi[k]),
                            "selected_hyperparams": chosen_summary[l],
                        }
                    )
            for l_base, l_exp in (("L0", "L1"), ("L1", "L2"), ("L0", "L2")):
                diff_d = draws[l_exp] - draws[l_base]
                lo = np.quantile(diff_d, 0.025, axis=0)
                hi = np.quantile(diff_d, 0.975, axis=0)
                for k, mname in enumerate(METRICS):
                    paired_rows.append(
                        {
                            "cohort": cohort,
                            "N": len(outcome),
                            "family": family,
                            "contrast": f"{l_exp}-{l_base}",
                            "metric": mname,
                            "base": float(pts[l_base][k]),
                            "expanded": float(pts[l_exp][k]),
                            "difference": float(pts[l_exp][k] - pts[l_base][k]),
                            "lower": float(lo[k]),
                            "upper": float(hi[k]),
                        }
                    )

    pd.DataFrame(paired_rows).to_csv(RESULTS_DIR / "E3_ML_PAIRED_RESULTS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(abs_rows).to_csv(RESULTS_DIR / "E3_ML_ABSOLUTE_RESULTS.csv", index=False, encoding="utf-8-sig")
    print(f"[Part 2] Complete in {time.time() - t0:.1f}s -> E3_ML_PAIRED_RESULTS.csv", flush=True)


if __name__ == "__main__":
    eng = get_engine()
    run_upgraded_ipw(eng)
    run_e3_ml(eng)
    print("ALL PART 1 & PART 2 COMPLETE.", flush=True)
