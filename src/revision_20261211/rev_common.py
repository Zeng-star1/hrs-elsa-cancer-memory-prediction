r"""Read-only E-drive engine loader and F-drive output manager.

Strictly keeps all temporary files, caches, and outputs inside F:\...\\REVISION_20261211.
Never writes to C:, D:, or E:.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True

REV_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REV_ROOT / "scripts"
RESULTS_DIR = REV_ROOT / "results"
FIGURES_DIR = REV_ROOT / "figures"
MANUSCRIPT_DIR = REV_ROOT / "manuscript"
GITHUB_DIR = REV_ROOT / "github_release"
TMP_DIR = REV_ROOT / "tmp"

for _d in (RESULTS_DIR, FIGURES_DIR, MANUSCRIPT_DIR, GITHUB_DIR, TMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["MPLCONFIGDIR"] = str(TMP_DIR / "mplconfig")
(TMP_DIR / "mplconfig").mkdir(parents=True, exist_ok=True)

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

E_PROJECT = Path(r"E:\2026.9.4new_idea\机器学习\0预测模型论文撰写\PHASE0_HRS_ELSA_POSTCANCER_COGNITION_20261010")
E_FROZEN = E_PROJECT / "CORRECTIVE_REANALYSIS_20261012"
E_EXPANSION = E_PROJECT / "INCREMENTAL_INFORMATION_EXPANSION_20261115"
E_SUB_V8 = E_PROJECT / "SUBMISSION_PACKAGE_V8_20261115" / "submission"
E_RAW = E_PROJECT.parent / "0正式启动" / "原始数据"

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

LAYER_COLS = {
    "L0": ["memory_at_L"],
    "L1": list(M0_P),
    "L2": list(M0_P) + ["nearest_pre_cancer_memory"],
    "L3": list(M1_P),
}
CONT_COLS = {
    "L0": ["memory_at_L"],
    "L1": ["age_at_L", "memory_at_L", "CESD", "multimorbidity_count"],
    "L2": ["age_at_L", "memory_at_L", "CESD", "multimorbidity_count", "nearest_pre_cancer_memory"],
    "L3": [
        "age_at_L",
        "memory_at_L",
        "CESD",
        "multimorbidity_count",
        "nearest_pre_cancer_memory",
        "pre_cancer_memory_slope",
    ],
}
BIN_COLS = ["sex", "self_rated_health_fair_or_worse", "mobility_any_difficulty"]
METRICS = ("RMSE", "MAE", "R2", "CITL", "calibration_slope")


def get_engine():
    """Load CORRECTIVE_REANALYSIS_20261012/common.py strictly read-only without creating E: folders."""
    if "common" in sys.modules:
        return sys.modules["common"]
    p = E_FROZEN / "common.py"
    source = p.read_text(encoding="utf-8-sig")
    start = source.index("for folder in ['qa'")
    end = source.index("EXPECTED=", start)
    source = source[:start] + source[end:]
    module = types.ModuleType("common")
    module.__file__ = str(p)
    sys.modules["common"] = module
    exec(compile(source, str(p), "exec"), module.__dict__)
    if str(E_FROZEN) not in sys.path:
        sys.path.insert(0, str(E_FROZEN))
    if str(E_EXPANSION) not in sys.path:
        sys.path.insert(0, str(E_EXPANSION))
    return module


def eval_metrics(y_true, y_pred):
    """Return (RMSE, MAE, R2, CITL, calibration_slope) matching kernel.metrics."""
    import numpy as np

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    err = y - p
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    citl = float(np.mean(y - p))
    pc = p - p.mean()
    denom = float(np.dot(pc, pc))
    slope = float(np.dot(pc, y - y.mean()) / denom) if denom > 0 else float("nan")
    return np.array([rmse, mae, r2, citl, slope], dtype=float)


def weighted_metrics(y_true, y_pred, w):
    """Weighted (RMSE, MAE, R2, CITL, calibration_slope) using mean-normalized weights."""
    import numpy as np

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    w = np.asarray(w, dtype=float)
    wn = w / np.sum(w)
    err = y - p
    rmse = float(np.sqrt(np.sum(wn * err * err)))
    mae = float(np.sum(wn * np.abs(err)))
    y_bar = float(np.sum(wn * y))
    p_bar = float(np.sum(wn * p))
    ss_res = float(np.sum(wn * err * err))
    ss_tot = float(np.sum(wn * (y - y_bar) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    citl = float(y_bar - p_bar)
    denom = float(np.sum(wn * (p - p_bar) ** 2))
    slope = float(np.sum(wn * (p - p_bar) * (y - y_bar)) / denom) if denom > 0 else float("nan")
    return np.array([rmse, mae, r2, citl, slope], dtype=float)


def design_matrix(train_df, eval_df, layer: str):
    """Fit median/mode imputation on train_df and return numeric design matrix (with intercept=False)."""
    import numpy as np

    cols = LAYER_COLS[layer]
    tr = train_df[cols].copy()
    ev = eval_df[cols].copy()
    parts_tr, parts_ev = [], []
    for c in CONT_COLS[layer]:
        med = float(tr[c].median())
        parts_tr.append(tr[c].fillna(med).to_numpy(dtype=float))
        parts_ev.append(ev[c].fillna(med).to_numpy(dtype=float))
    if layer != "L0":
        for c in BIN_COLS:
            mode = float(tr[c].dropna().mode().iloc[0])
            parts_tr.append(tr[c].fillna(mode).to_numpy(dtype=float))
            parts_ev.append(ev[c].fillna(mode).to_numpy(dtype=float))
        edu_mode = float(tr["harmonized_education"].dropna().mode().iloc[0])
        etr = tr["harmonized_education"].fillna(edu_mode).to_numpy(dtype=float)
        eev = ev["harmonized_education"].fillna(edu_mode).to_numpy(dtype=float)
        # Reference level = 1 (less than upper secondary); indicators for 2 and 3
        parts_tr.append((etr == 2).astype(float))
        parts_tr.append((etr == 3).astype(float))
        parts_ev.append((eev == 2).astype(float))
        parts_ev.append((eev == 3).astype(float))
    X_tr = np.column_stack(parts_tr)
    X_ev = np.column_stack(parts_ev)
    return X_tr, X_ev


def fit_predict_ols(train_df, y_train, eval_df, layer: str):
    """Fit unpenalized OLS via SVD using training-only imputation and predict on eval_df."""
    import numpy as np

    X_tr, X_ev = design_matrix(train_df, eval_df, layer)
    A_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    A_ev = np.column_stack([np.ones(len(X_ev)), X_ev])
    u, s, vt = np.linalg.svd(A_tr, full_matrices=False)
    if not (s > 1e-14 * s.max()).all():
        raise ValueError(f"Rank-deficient OLS design for {layer}")
    beta = vt.T @ ((1.0 / s)[:, None] * u.T) @ np.asarray(y_train, dtype=float)
    return A_ev @ beta
