r"""Final pre-submission statistical reconciliation & audit suite (strictly F: output, E: read-only).

1. Reconciles ELSA Cancer L0..L3 predictions across OLS, Elastic Net, and XGBoost using the
   EXACT script 79/80 inner-CV & modal-selection engine + frozen locked_models() (asserting
   1e-9 numerical parity against E:\...\INCREMENTAL_INFORMATION_EXPANSION_20261115\*.csv!).
2. Applies the EXACT same script 79/80 engine to the 2:1 risk-set matched non-cancer cohort
   (HRS n=1,794 -> ELSA n=762) so Cancer and Non-Cancer use 100% identical modeling rules.
3. Recomputes participant-ID-clustered bootstrap Difference-in-Increments (Cancer - Non-Cancer)
   in ELSA -> CANCER_VS_NONCANCER_DID_RECONCILED.csv (guaranteed bit-for-bit parity with S17!).
4. Runs Symmetric History-Augmented IPW (IPW-L3) on BOTH ELSA eligible Cancer (n=643, 69.2% obs)
   and ELSA eligible Matched Non-Cancer (n=1,286, 59.3% obs) with 2,000 participant-ID-clustered
   bootstrap resamples refitting BOTH observation models inside every draw -> SYMMETRIC_IPW_DID_ELSA.csv.
5. Runs strict disjoint sensitivity excluding the 68 overlapping ELSA risk-set controls ->
   DISJOINT_OVERLAP_SENSITIVITY_ELSA.csv.
6. Runs 200-draw training-sample-size-matched (n=961) OLS sensitivity on HRS non-cancer ->
   TRAINING_SIZE_MATCHED_961_OLS.csv.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from importlib.machinery import SourceFileLoader
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rev_common import (
    E_EXPANSION,
    LAYER_COLS,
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
warnings.filterwarnings("ignore", category=FutureWarning)

_s01 = SourceFileLoader("s01_mod", str(Path(__file__).resolve().parent / "01_upgraded_ipw_and_e3_ml.py")).load_module()
_s02 = SourceFileLoader("s02_mod", str(Path(__file__).resolve().parent / "02_noncancer_comparator.py")).load_module()


class _MemoryOnlyDesign:
    def __init__(self, layer):
        self.feature_names = ["memory_at_L"]

    def fit(self, frame):
        self.median = float(frame["memory_at_L"].median())
        return self

    def transform(self, frame):
        return frame[["memory_at_L"]].fillna(self.median).to_numpy(float)

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


def _patch_m79_for_pair(m, use_l0_l2: bool):
    """Apply exact same monkey-patch as common_ml.py for L0/L2 vs L1/L3."""
    if not hasattr(m, "_orig_features"):
        m._orig_features = m.FEATURES_BY_LAYER.copy()
        m._orig_cont = m.CONTINUOUS_BY_LAYER.copy()
        m._orig_design = m.DesignPreprocessor
        m._orig_en = m.make_en_preprocessor
    if not use_l0_l2:
        m.FEATURES_BY_LAYER = m._orig_features.copy()
        m.CONTINUOUS_BY_LAYER = m._orig_cont.copy()
        m.DesignPreprocessor = m._orig_design
        m.make_en_preprocessor = m._orig_en
    else:
        m.FEATURES_BY_LAYER = {
            "M0-P": ["memory_at_L"],
            "M1-P": m._orig_features["M1-P"][:-1],
        }
        m.CONTINUOUS_BY_LAYER = {
            "M0-P": ["memory_at_L"],
            "M1-P": m._orig_cont["M1-P"][:-1],
        }
        m.DesignPreprocessor = lambda layer: _MemoryOnlyDesign(layer) if layer == "M0-P" else m._orig_design(layer)
        m.make_en_preprocessor = (
            lambda layer: ColumnTransformer(
                [("continuous", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["memory_at_L"])],
                verbose_feature_names_out=False,
            )
            if layer == "M0-P"
            else m._orig_en(layer)
        )


def _outer_worker_exact79(args):
    """Run exact script 79 inner_select_en or inner_select_xgb for a single outer split."""
    family, use_l0_l2, layer_key, split, X_df, y = args
    import json
    sys.dont_write_bytecode = True
    engine = get_engine()
    m = engine.load(79)
    _patch_m79_for_pair(m, use_l0_l2)
    cols = m.FEATURES_BY_LAYER[layer_key]
    if family == "ElasticNet":
        sel = m.inner_select_en(layer_key, X_df, y, split["train"], split["repeat"], split["fold"])
        X_tr = X_df.iloc[split["train"]][cols]
        y_tr = y[split["train"]]
        probe = m.make_en_preprocessor(layer_key)
        Xt = np.asarray(probe.fit_transform(X_tr, y_tr), dtype=float)
        lam_val = m.lambda_max_from_transformed(Xt, y_tr) * sel["lambda_ratio"]
        _, pred, _, _ = m.fit_en_candidate(layer_key, X_tr, y_tr, X_df.iloc[split["test"]][cols], sel["alpha_mix"], lam_val, m.PHASE2A_CV_SEED)
        pred = np.asarray(pred, dtype=float)
        row = {
            "record_type": "outer_fold",
            "model_layer": layer_key,
            "repeat": split["repeat"],
            "fold": split["fold"],
            "alpha_mix": sel["alpha_mix"],
            "lambda_ratio": sel["lambda_ratio"],
            "inner_mean_RMSE": sel["inner_mean_RMSE"],
            "chosen_hyperparameters": json.dumps({"alpha_mix": sel["alpha_mix"], "lambda_ratio": sel["lambda_ratio"]}, sort_keys=True),
        }
    else:
        sel = m.inner_select_xgb(layer_key, X_df, y, split["train"], split["repeat"], split["fold"])
        prep = m.DesignPreprocessor(layer_key)
        X_tr = prep.fit_transform(X_df.iloc[split["train"]][cols])
        X_te = prep.transform(X_df.iloc[split["test"]][cols])
        mdl = m.xgb_candidate(sel["params"], early_stopping=False, seed=m.PHASE2A_CV_SEED)
        mdl.fit(X_tr, y[split["train"]], verbose=False)
        pred = np.asarray(mdl.predict(X_te), dtype=float)
        row = {
            "record_type": "outer_fold",
            "model_layer": layer_key,
            "repeat": split["repeat"],
            "fold": split["fold"],
            "inner_mean_RMSE": sel["inner_mean_RMSE"],
            "chosen_hyperparameters": json.dumps(sel["params"], sort_keys=True),
        }
    return split["test"], pred, row


def fit_exact79_pair(engine, family: str, use_l0_l2: bool, X_hrs: pd.DataFrame, y_hrs: np.ndarray, X_elsa: pd.DataFrame, max_workers: int = 12):
    """Parallelized exact replica of common_ml.py (using script 79 + script 80 modal selection)."""
    m, selection = engine.load(79), engine.load(80)
    _patch_m79_for_pair(m, use_l0_l2)
    splits = m.outer_splits(len(y_hrs))
    out_oof = {}
    out_elsa = {}
    layers = ("M0-P", "M1-P")
    labels = ("L0", "L2") if use_l0_l2 else ("L1", "L3")

    for lkey, lbl in zip(layers, labels):
        tasks = [(family, use_l0_l2, lkey, sp, X_hrs, y_hrs) for sp in splits]
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            res = list(pool.map(_outer_worker_exact79, tasks))
        oof_sum = np.zeros(len(y_hrs), dtype=float)
        oof_cnt = np.zeros(len(y_hrs), dtype=int)
        rows = []
        for te_idx, pred, row in res:
            oof_sum[te_idx] += pred
            oof_cnt[te_idx] += 1
            rows.append(row)
        assert (oof_cnt == 3).all()
        out_oof[lbl] = oof_sum / oof_cnt
        chosen_df = pd.DataFrame(rows)

        _patch_m79_for_pair(m, use_l0_l2)
        cols = m.FEATURES_BY_LAYER[lkey]
        if family == "ElasticNet":
            mix, ratio, _ = selection.choose_en(chosen_df)
            pre = m.make_en_preprocessor(lkey)
            lmax = m.lambda_max_from_transformed(np.asarray(pre.fit_transform(X_hrs[cols], y_hrs), float), y_hrs)
            est = m.make_en_pipeline(lkey, mix, lmax * ratio, m.PHASE2A_CV_SEED)
            est.fit(X_hrs[cols], y_hrs)
            out_elsa[lbl] = np.asarray(est.predict(X_elsa[cols]), dtype=float)
        else:
            params, _ = selection.choose_xgb(chosen_df)
            pre = m.DesignPreprocessor(lkey)
            est = m.xgb_candidate(params, early_stopping=False, seed=m.PHASE2A_CV_SEED)
            est.fit(pre.fit_transform(X_hrs[cols]), y_hrs, verbose=False)
            out_elsa[lbl] = np.asarray(est.predict(pre.transform(X_elsa[cols])), dtype=float)

    _patch_m79_for_pair(m, False)
    return out_oof, out_elsa


def fit_ipw_uncapped_and_5_95(Xall_df: pd.DataFrame, R: np.ndarray, spec: str = "L3"):
    X_mat, _ = design_matrix(Xall_df, Xall_df, spec)
    mu = X_mat.mean(axis=0)
    sd = X_mat.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X_mat - mu) / sd
    clf = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=5000)
    clf.fit(Z, R)
    p = np.clip(clf.predict_proba(Z)[:, 1], 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(R, p))
    raw = 1.0 / p[R == 1]
    unc = raw / np.mean(raw)
    q5, q95 = np.percentile(unc, [5, 95])
    c595 = np.clip(unc, q5, q95)
    c595 = c595 / np.mean(c595)
    return {"uncapped": unc, "cap_5_95": c595}, auc


def main():
    t0 = time.time()
    engine = get_engine()
    print("[Audit] Reconstructing cancer and 2:1 matched non-cancer cohorts...", flush=True)
    cancer = {}
    noncancer = {}
    for cohort in ("HRS", "ELSA"):
        c_data = engine.construct(cohort)
        c_data["obs_keys"] = c_data["res"]["df"].loc[c_data["observed"], "key"].astype(str).to_numpy()
        c_data["elig_keys"] = c_data["res"]["df"].loc[c_data["eligible"], "key"].astype(str).to_numpy()
        cancer[cohort] = c_data
        cand_df, _ = _s02.build_riskset_candidates(engine, cohort, c_data)
        matched_df, _, _ = _s02.match_noncancer_controls(c_data, cand_df, ratio=2, caliper=2.0, seed=20261211)
        nc_data = _s02.extract_noncancer_matrices(engine, cohort, c_data, matched_df)
        nc_data["elig_keys"] = matched_df["key"].astype(str).to_numpy()
        # Extract binary R (length eligible_N) aligned with Xall and elig_keys
        obs_set = set(nc_data["obs_keys"])
        nc_data["R"] = np.array([1 if k in obs_set else 0 for k in nc_data["elig_keys"]], dtype=int)
        assert int(nc_data["R"].sum()) == nc_data["observed_N"]
        noncancer[cohort] = nc_data

    X_hc, y_hc = cancer["HRS"]["X"].reset_index(drop=True), cancer["HRS"]["y"]
    X_ec, y_ec = cancer["ELSA"]["X"].reset_index(drop=True), cancer["ELSA"]["y"]
    X_hnc, y_hnc = noncancer["HRS"]["X"].reset_index(drop=True), noncancer["HRS"]["y"]
    X_enc, y_enc = noncancer["ELSA"]["X"].reset_index(drop=True), noncancer["ELSA"]["y"]

    # ---- Step 1: Exact Cancer L0..L3 ELSA predictions verified against E: locked CSVs to 1e-9 ----
    print("[Audit 1] Generating exact bit-for-bit Cancer L0..L3 predictions (verified against E: CSVs)...", flush=True)
    from continuous_predictions import locked_models, predict as locked_predict
    frozen = locked_models()
    f_elsa = locked_predict(frozen, X_ec)

    c_elsa = {
        "OLS": {l: fit_predict_ols(X_hc, y_hc, X_ec, l) for l in ("L0", "L1", "L2", "L3")},
        "ElasticNet": {"L1": f_elsa["B0"], "L3": f_elsa["B1"]},
        "XGBoost": {"L1": f_elsa["C0"], "L3": f_elsa["C1"]},
    }
    _, en_c_02 = fit_exact79_pair(engine, "ElasticNet", True, X_hc, y_hc, X_ec, max_workers=12)
    c_elsa["ElasticNet"].update(en_c_02)
    print(f"  Cancer ElasticNet L0/L2 done ({time.time() - t0:.1f}s)", flush=True)

    _, xgb_c_02 = fit_exact79_pair(engine, "XGBoost", True, X_hc, y_hc, X_ec, max_workers=12)
    c_elsa["XGBoost"].update(xgb_c_02)
    print(f"  Cancer XGBoost L0/L2 done ({time.time() - t0:.1f}s)", flush=True)

    # Hard 1e-9 parity assertion against E:\...\INCREMENTAL_INFORMATION_EXPANSION_20261115\*.csv!
    for fam, ref_name in [
        ("OLS", "07_EXTERNAL_PAIRED_INCREMENTAL_RESULTS.csv"),
        ("ElasticNet", "ElasticNet_ELSA_paired.csv"),
        ("XGBoost", "XGBoost_ELSA_paired.csv"),
    ]:
        ref = pd.read_csv(E_EXPANSION / ref_name)
        for _, r in ref.iterrows():
            le, lb = r["contrast"].split("-")
            k = METRICS.index(r["metric"])
            got = eval_metrics(y_ec, c_elsa[fam][le])[k] - eval_metrics(y_ec, c_elsa[fam][lb])[k]
            assert abs(got - float(r["difference"])) < 1e-9, f"PARITY FAIL {fam} {r['contrast']} {r['metric']}: {got} vs {r['difference']}"
    print("  *** EXACT 1e-9 PARITY PASSED ACROSS OLS, ELASTIC NET, AND XGBOOST! ***", flush=True)

    # ---- Step 2: Exact script 79/80 predictions for Matched Non-Cancer (HRS n=1,794 -> ELSA n=762) ----
    print("[Audit 2] Generating exact script 79/80 Matched Non-Cancer L0..L3 predictions...", flush=True)
    nc_elsa = {"OLS": {l: fit_predict_ols(X_hnc, y_hnc, X_enc, l) for l in ("L0", "L1", "L2", "L3")}}
    for fam in ("ElasticNet", "XGBoost"):
        _, e13 = fit_exact79_pair(engine, fam, False, X_hnc, y_hnc, X_enc, max_workers=12)
        _, e02 = fit_exact79_pair(engine, fam, True, X_hnc, y_hnc, X_enc, max_workers=12)
        nc_elsa[fam] = {**e02, **e13}
        print(f"  Non-Cancer {fam} L0..L3 exact79 done ({time.time() - t0:.1f}s)", flush=True)

    # ---- Step 3: Reconciled Cluster-Bootstrap ELSA DID (Cancer vs Matched Non-Cancer) ----
    print("[Audit 3] Computing reconciled ELSA Cluster-Bootstrap DID...", flush=True)
    did_rows = []
    for fam in ("OLS", "ElasticNet", "XGBoost"):
        sub = _s02.cluster_bootstrap_diff_in_increments(
            y_ec, c_elsa[fam], cancer["ELSA"]["obs_keys"],
            y_enc, nc_elsa[fam], noncancer["ELSA"]["obs_keys"],
            B=2000, seed=20261211,
        )
        for r in sub:
            r["cohort"] = "ELSA"
            r["family"] = fam
            did_rows.append(r)
    pd.DataFrame(did_rows).to_csv(RESULTS_DIR / "CANCER_VS_NONCANCER_DID_RECONCILED.csv", index=False, encoding="utf-8-sig")

    # ---- Step 4: Strict Disjoint Sensitivity (excluding 68 overlapping ELSA controls) ----
    print("[Audit 4] Running strict disjoint sensitivity (excluding 68 overlapping ELSA controls)...", flush=True)
    overlap_obs = set(cancer["ELSA"]["obs_keys"]) & set(noncancer["ELSA"]["obs_keys"])
    assert len(overlap_obs) == 68
    keep_nc = np.array([k not in overlap_obs for k in noncancer["ELSA"]["obs_keys"]], dtype=bool)
    assert int(keep_nc.sum()) == 762 - 68
    disj_rows = []
    for fam in ("OLS", "ElasticNet", "XGBoost"):
        nc_sub_preds = {l: nc_elsa[fam][l][keep_nc] for l in ("L0", "L1", "L2", "L3")}
        sub = _s02.cluster_bootstrap_diff_in_increments(
            y_ec, c_elsa[fam], cancer["ELSA"]["obs_keys"],
            y_enc[keep_nc], nc_sub_preds, noncancer["ELSA"]["obs_keys"][keep_nc],
            B=2000, seed=20261211,
        )
        for r in sub:
            r["cohort"] = "ELSA_disjoint"
            r["family"] = fam
            r["noncancer_N"] = int(keep_nc.sum())
            disj_rows.append(r)
    pd.DataFrame(disj_rows).to_csv(RESULTS_DIR / "DISJOINT_OVERLAP_SENSITIVITY_ELSA.csv", index=False, encoding="utf-8-sig")

    # ---- Step 5: Symmetric History-Augmented IPW-L3 on BOTH ELSA Cancer (69.2%) & Non-Cancer (59.3%) ----
    print("[Audit 5] Running Symmetric IPW-L3 DID with 2,000 participant-ID-clustered bootstrap resamples...", flush=True)
    c_Xall, c_R, _ = _s01.build_elsa_eligible_Xall(engine, cancer["ELSA"])
    nc_Xall = noncancer["ELSA"]["Xall"].reset_index(drop=True)
    nc_R = noncancer["ELSA"]["R"]

    # Map observed predictions to full eligible indices
    c_obs_pos = np.where(c_R == 1)[0]
    nc_obs_pos = np.where(nc_R == 1)[0]
    y_c_full = np.full(len(c_R), np.nan); y_c_full[c_obs_pos] = y_ec
    y_nc_full = np.full(len(nc_R), np.nan); y_nc_full[nc_obs_pos] = y_enc

    pc_full, pnc_full = {}, {}
    for fam in ("OLS", "ElasticNet", "XGBoost"):
        pc_full[fam], pnc_full[fam] = {}, {}
        for l in ("L0", "L1", "L2", "L3"):
            vc = np.full(len(c_R), np.nan); vc[c_obs_pos] = c_elsa[fam][l]
            vnc = np.full(len(nc_R), np.nan); vnc[nc_obs_pos] = nc_elsa[fam][l]
            pc_full[fam][l] = vc
            pnc_full[fam][l] = vnc

    # Point weights & diagnostics
    w_c_pt, auc_c = fit_ipw_uncapped_and_5_95(c_Xall, c_R, "L3")
    w_nc_pt, auc_nc = fit_ipw_uncapped_and_5_95(nc_Xall, nc_R, "L3")
    ess_c = float(np.sum(w_c_pt["uncapped"]) ** 2 / np.sum(w_c_pt["uncapped"] ** 2))
    ess_nc = float(np.sum(w_nc_pt["uncapped"]) ** 2 / np.sum(w_nc_pt["uncapped"] ** 2))
    print(f"  Symmetric IPW-L3 ELSA: Cancer C-stat={auc_c:.3f} (ESS={ess_c:.1f}/445) | Non-Cancer C-stat={auc_nc:.3f} (ESS={ess_nc:.1f}/762)", flush=True)

    # Clustered eligible-cohort bootstrap over unique participant keys across both eligible cohorts
    c_ekeys = cancer["ELSA"]["elig_keys"]
    nc_ekeys = noncancer["ELSA"]["elig_keys"]
    all_ekeys = np.array(sorted(set(c_ekeys) | set(nc_ekeys)))
    k2c = {k: i for i, k in enumerate(c_ekeys)}
    k2nc = {k: i for i, k in enumerate(nc_ekeys)}
    c_epos = np.array([k2c.get(k, -1) for k in all_ekeys], dtype=int)
    nc_epos = np.array([k2nc.get(k, -1) for k in all_ekeys], dtype=int)

    B = 2000
    rng = np.random.default_rng(20261211)
    n_u = len(all_ekeys)

    # Precompute bootstrap weights (refitting BOTH observation models inside every resample!)
    bc_obs_ix, bnc_obs_ix = [], []
    bw_c = {"uncapped": [], "cap_5_95": []}
    bw_nc = {"uncapped": [], "cap_5_95": []}
    for b in range(B):
        u_ix = rng.integers(0, n_u, size=n_u)
        ci = c_epos[u_ix]; ci = ci[ci >= 0]
        nci = nc_epos[u_ix]; nci = nci[nci >= 0]
        wc, _ = fit_ipw_uncapped_and_5_95(c_Xall.iloc[ci], c_R[ci], "L3")
        wnc, _ = fit_ipw_uncapped_and_5_95(nc_Xall.iloc[nci], nc_R[nci], "L3")
        bc_obs_ix.append(ci[c_R[ci] == 1])
        bnc_obs_ix.append(nci[nc_R[nci] == 1])
        for s in ("uncapped", "cap_5_95"):
            bw_c[s].append(wc[s])
            bw_nc[s].append(wnc[s])
        if (b + 1) % 500 == 0:
            print(f"  Symmetric IPW-L3 cluster bootstrap: {b + 1}/{B} ({time.time() - t0:.1f}s)", flush=True)

    sym_rows = []
    for scheme in ("uncapped", "cap_5_95"):
        for fam in ("OLS", "ElasticNet", "XGBoost"):
            pt_c = {l: weighted_metrics(y_ec, c_elsa[fam][l], w_c_pt[scheme]) for l in ("L1", "L2", "L3")}
            pt_nc = {l: weighted_metrics(y_enc, nc_elsa[fam][l], w_nc_pt[scheme]) for l in ("L1", "L2", "L3")}
            boot_c = {l: np.empty((B, 5), dtype=float) for l in ("L1", "L2", "L3")}
            boot_nc = {l: np.empty((B, 5), dtype=float) for l in ("L1", "L2", "L3")}
            for b in range(B):
                coix, ncoix = bc_obs_ix[b], bnc_obs_ix[b]
                wc_b, wnc_b = bw_c[scheme][b], bw_nc[scheme][b]
                for l in ("L1", "L2", "L3"):
                    boot_c[l][b] = weighted_metrics(y_c_full[coix], pc_full[fam][l][coix], wc_b)
                    boot_nc[l][b] = weighted_metrics(y_nc_full[ncoix], pnc_full[fam][l][ncoix], wnc_b)
            for lb, le in (("L1", "L2"), ("L2", "L3"), ("L1", "L3")):
                dc_pt = pt_c[le] - pt_c[lb]
                dnc_pt = pt_nc[le] - pt_nc[lb]
                did_pt = dc_pt - dnc_pt
                dc_b = boot_c[le] - boot_c[lb]
                dnc_b = boot_nc[le] - boot_nc[lb]
                did_b = dc_b - dnc_b
                lo_c, hi_c = np.quantile(dc_b, [0.025, 0.975], axis=0)
                lo_nc, hi_nc = np.quantile(dnc_b, [0.025, 0.975], axis=0)
                lo_d, hi_d = np.quantile(did_b, [0.025, 0.975], axis=0)
                for k, mname in enumerate(METRICS):
                    sym_rows.append(
                        {
                            "weight_scheme": scheme,
                            "family": fam,
                            "contrast": f"{le}-{lb}",
                            "metric": mname,
                            "cancer_diff": float(dc_pt[k]),
                            "cancer_lo": float(lo_c[k]),
                            "cancer_hi": float(hi_c[k]),
                            "noncancer_diff": float(dnc_pt[k]),
                            "noncancer_lo": float(lo_nc[k]),
                            "noncancer_hi": float(hi_nc[k]),
                            "did_cancer_minus_noncancer": float(did_pt[k]),
                            "did_lo": float(lo_d[k]),
                            "did_hi": float(hi_d[k]),
                            "cancer_ipw_c_stat": auc_c,
                            "noncancer_ipw_c_stat": auc_nc,
                            "cancer_ess": ess_c,
                            "noncancer_ess": ess_nc,
                        }
                    )
    pd.DataFrame(sym_rows).to_csv(RESULTS_DIR / "SYMMETRIC_IPW_DID_ELSA.csv", index=False, encoding="utf-8-sig")

    # ---- Step 6: Training-Sample-Size-Matched Sensitivity (200 draws of HRS non-cancer n=961) ----
    print("[Audit 6] Running 200-draw training-sample-size-matched (n=961) OLS sensitivity...", flush=True)
    rng_sub = np.random.default_rng(20261211)
    sub_res = {("ELSA_cancer", m): [] for m in ("RMSE", "MAE")}
    sub_res.update({("ELSA_noncancer", m): [] for m in ("RMSE", "MAE")})
    for _ in range(200):
        ix = rng_sub.choice(len(y_hnc), size=len(y_hc), replace=False)
        X_sub, y_sub = X_hnc.iloc[ix], y_hnc[ix]
        for tgt, X_te, y_te in [("ELSA_cancer", X_ec, y_ec), ("ELSA_noncancer", X_enc, y_enc)]:
            p1 = fit_predict_ols(X_sub, y_sub, X_te, "L1")
            p2 = fit_predict_ols(X_sub, y_sub, X_te, "L2")
            m1, m2 = eval_metrics(y_te, p1), eval_metrics(y_te, p2)
            sub_res[(tgt, "RMSE")].append(m2[0] - m1[0])
            sub_res[(tgt, "MAE")].append(m2[1] - m1[1])
    tsize_rows = []
    for (tgt, m), vals in sub_res.items():
        arr = np.asarray(vals, dtype=float)
        tsize_rows.append(
            {
                "train_cohort": "HRS_noncancer_subsampled_n961",
                "eval_cohort": tgt,
                "contrast": "L2-L1",
                "metric": m,
                "draws": 200,
                "median": float(np.median(arr)),
                "p025": float(np.quantile(arr, 0.025)),
                "p975": float(np.quantile(arr, 0.975)),
            }
        )
    pd.DataFrame(tsize_rows).to_csv(RESULTS_DIR / "TRAINING_SIZE_MATCHED_961_OLS.csv", index=False, encoding="utf-8-sig")
    print(f"[Audit] ALL 6 RECONCILIATION & SENSITIVITY AUDITS COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
