r"""Generate 4 publication-grade main figures (600 DPI PNG + vector PDF) on F: drive.

Reads verified results from E:\...\INCREMENTAL_INFORMATION_EXPANSION_20261115 and
F:\...\REVISION_20261211\results. Writes strictly to F:\...\REVISION_20261211\figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev_common import E_EXPANSION, FIGURES_DIR, RESULTS_DIR  # sets MPLCONFIGDIR on F:

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# Clean publication styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colorblind-safe Okabe-Ito inspired palette
C_NAVY = "#1B4F72"
C_TEAL = "#148F77"
C_ORANGE = "#D35400"
C_SLATE = "#5D6D7E"
C_RED = "#B03A2E"
C_BLUE = "#2E86C1"
C_LIGHT = "#D6EAF8"


def save_fig(fig, stem: str):
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf", flush=True)


def make_figure1():
    """Fig 1: (A) E3 Eligibility coverage & excluded 1-record vulnerability; (B) Matched non-cancer balance Love plot."""
    e3_feas = pd.read_csv(E_EXPANSION / "08_ONE_HISTORY_FEASIBILITY_AND_RESULTS.csv")
    e3_char = pd.read_csv(E_EXPANSION / "E3_observed_characteristics.csv")
    bal = pd.read_csv(RESULTS_DIR / "NONCANCER_COVARIATE_BALANCE.csv")

    fig = plt.figure(figsize=(13.6, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.25, 1.35])

    # Panel A: Coverage bar chart (>=2 vs >=1 prior records)
    ax0 = fig.add_subplot(gs[0, 0])
    cohorts = ["HRS\n(USA)", "ELSA\n(England)"]
    x = np.arange(2)
    w = 0.34
    cov_2 = [
        100.0 * e3_feas[(e3_feas.cohort == c) & (e3_feas.group == "two_or_more")]["observed_fraction_of_base"].iloc[0]
        for c in ("HRS", "ELSA")
    ]
    cov_1 = [
        100.0 * e3_feas[(e3_feas.cohort == c) & (e3_feas.group == "one_or_more")]["observed_fraction_of_base"].iloc[0]
        for c in ("HRS", "ELSA")
    ]
    n_2 = [int(e3_feas[(e3_feas.cohort == c) & (e3_feas.group == "two_or_more")]["observed_N"].iloc[0]) for c in ("HRS", "ELSA")]
    n_1 = [int(e3_feas[(e3_feas.cohort == c) & (e3_feas.group == "one_or_more")]["observed_N"].iloc[0]) for c in ("HRS", "ELSA")]

    b1 = ax0.bar(x - w / 2, cov_2, width=w, color=C_SLATE, label="≥2 prior assessments (L3)")
    b2 = ax0.bar(x + w / 2, cov_1, width=w, color=C_TEAL, label="≥1 prior assessment (L2)")
    for rect, n in zip(b1, n_2):
        h = rect.get_height()
        ax0.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{h:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=7.5)
    for rect, n in zip(b2, n_1):
        h = rect.get_height()
        ax0.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{h:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cohorts)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel("Eligible Cancer Patients Covered (%)")
    ax0.set_title("A. Applicability Gain (≥1 vs ≥2 Records)", loc="left", pad=8)
    ax0.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=1)

    # Panel B: Vulnerability gap (SMD of 1-record-only minus >=2-record cancer participants)
    ax1 = fig.add_subplot(gs[0, 1])
    feats = [
        ("nearest_pre_cancer_memory", "Nearest prior memory"),
        ("memory_at_L", "Landmark memory"),
        ("mobility_any_difficulty", "Any mobility difficulty"),
        ("CESD", "Depressive symptoms (CES-D)"),
        ("self_rated_health_fair_or_worse", "Fair/poor self-rated health"),
        ("multimorbidity_count", "Multimorbidity count"),
        ("age_at_L", "Age at landmark"),
    ]
    y_pos = np.arange(len(feats))
    for cohort, color, marker, dy in [("HRS", C_NAVY, "o", 0.14), ("ELSA", C_ORANGE, "s", -0.14)]:
        smds = []
        for fkey, _ in feats:
            r_add = e3_char[(e3_char.cohort == cohort) & (e3_char.group == "added_one_record") & (e3_char.feature == fkey)].iloc[0]
            r_org = e3_char[(e3_char.cohort == cohort) & (e3_char.group == "original") & (e3_char.feature == fkey)].iloc[0]
            s_pool = np.sqrt(0.5 * (float(r_add["sd"]) ** 2 + float(r_org["sd"]) ** 2))
            smds.append((float(r_add["mean"]) - float(r_org["mean"])) / s_pool)
        ax1.scatter(smds, y_pos + dy, color=color, marker=marker, s=46, label=cohort, zorder=4)
        for val, yp in zip(smds, y_pos + dy):
            ax1.plot([0, val], [yp, yp], color=color, alpha=0.35, lw=1.2, zorder=2)

    ax1.axvline(0, color="#333333", lw=0.9, ls="--")
    ax1.axvspan(-0.1, 0.1, color="#EAECEE", alpha=0.6, zorder=0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in feats])
    ax1.invert_yaxis()
    ax1.set_xlim(-0.58, 0.42)
    ax1.set_xlabel("SMD (1-Record-Only − ≥2-Record Group)")
    ax1.set_title("B. Patients Excluded by Slope Gate", loc="left", pad=8)
    ax1.legend(frameon=False, loc="lower left")

    # Panel C: Cancer vs 2:1 Risk-set Matched Non-Cancer Love plot
    ax2 = fig.add_subplot(gs[0, 2])
    bal_feats = [
        ("age_at_L", "Age (matched)"),
        ("sex", "Male sex (matched)"),
        ("harmonized_education_lvl3", "Tertiary education"),
        ("memory_at_L", "Landmark memory"),
        ("nearest_pre_cancer_memory", "Nearest prior memory"),
        ("pre_cancer_memory_slope", "Prior memory slope"),
        ("mobility_any_difficulty", "Any mobility difficulty"),
        ("CESD", "Depressive symptoms"),
        ("multimorbidity_count", "Multimorbidity count"),
        ("self_rated_health_fair_or_worse", "Fair/poor self-rated health"),
    ]
    yb = np.arange(len(bal_feats))
    for cohort, color, marker, dy in [("HRS", C_NAVY, "o", 0.14), ("ELSA", C_ORANGE, "s", -0.14)]:
        vals = [
            float(bal[(bal.cohort == cohort) & (bal.feature == fk)]["smd_cancer_minus_noncancer"].iloc[0])
            for fk, _ in bal_feats
        ]
        ax2.scatter(vals, yb + dy, color=color, marker=marker, s=42, label=cohort, zorder=4)
    ax2.axvline(0, color="#333333", lw=0.9, ls="--")
    ax2.axvline(0.1, color="#888888", lw=0.7, ls=":")
    ax2.axvline(-0.1, color="#888888", lw=0.7, ls=":")
    ax2.axvspan(-0.1, 0.1, color="#EAECEE", alpha=0.55, zorder=0)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([lbl for _, lbl in bal_feats])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.22, 0.42)
    ax2.set_xlabel("SMD (Cancer − Matched Non-Cancer)")
    ax2.set_title("C. Risk-Set Matched Comparator Balance", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper right")

    save_fig(fig, "Figure1_Applicability_and_Comparator_Balance")


def make_figure2():
    """Fig 2: Four-layer incremental RMSE decomposition (L1-L0, L2-L1, L3-L2, L3-L1) across HRS & ELSA, Common & E3."""
    hrs_ols = pd.read_csv(E_EXPANSION / "06_COMMON_SAMPLE_INCREMENTAL_RESULTS.csv")
    elsa_ols = pd.read_csv(E_EXPANSION / "07_EXTERNAL_PAIRED_INCREMENTAL_RESULTS.csv")
    hrs_en = pd.read_csv(E_EXPANSION / "ElasticNet_HRS_paired.csv")
    elsa_en = pd.read_csv(E_EXPANSION / "ElasticNet_ELSA_paired.csv")
    hrs_xgb = pd.read_csv(E_EXPANSION / "XGBoost_HRS_paired.csv")
    elsa_xgb = pd.read_csv(E_EXPANSION / "XGBoost_ELSA_paired.csv")
    e3_ols = pd.read_csv(E_EXPANSION / "E3_PAIRED_RESULTS.csv")
    e3_ml = pd.read_csv(RESULTS_DIR / "E3_ML_PAIRED_RESULTS.csv")

    common_hrs = pd.concat([hrs_ols, hrs_en, hrs_xgb], ignore_index=True)
    common_elsa = pd.concat([elsa_ols, elsa_en, elsa_xgb], ignore_index=True)
    e3_all = pd.concat([e3_ols, e3_ml], ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), sharex="col", gridspec_kw={"hspace": 0.34, "wspace": 0.22})

    fams = [("OLS", C_NAVY, "o", -0.20), ("ElasticNet", C_TEAL, "s", 0.0), ("XGBoost", C_ORANGE, "^", 0.20)]

    # Top row: Common sample (≥2 prior records) — 4 contrasts
    c4 = [
        ("L1-L0", "L1 − L0\n(+ Geriatric state)"),
        ("L2-L1", "L2 − L1\n(+ 1 prior memory)"),
        ("L3-L2", "L3 − L2\n(+ Multiyear slope)"),
        ("L3-L1", "L3 − L1\n(Total history)"),
    ]
    for col_i, (df_src, title) in enumerate([
        (common_hrs, "A. HRS Internal Validation (≥2 Prior Records, n = 961)"),
        (common_elsa, "B. ELSA External Validation (≥2 Prior Records, n = 445)"),
    ]):
        ax = axes[0, col_i]
        ypos = np.arange(len(c4))
        ax.axvline(0, color="#222222", lw=0.9, ls="--")
        ax.axhspan(1.5, 2.5, color="#FEF9E7", alpha=0.85, zorder=0)
        for fam, color, mk, dy in fams:
            for j, (ckey, _) in enumerate(c4):
                r = df_src[(df_src.family == fam) & (df_src.contrast == ckey) & (df_src.metric == "RMSE")].iloc[0]
                diff, lo, hi = float(r["difference"]), float(r["lower"]), float(r["upper"])
                ax.errorbar(
                    diff, j + dy, xerr=[[diff - lo], [hi - diff]],
                    fmt=mk, color=color, ecolor=color, elinewidth=1.3, capsize=2.8, markersize=5.5,
                    label=fam if j == 0 else None, zorder=4,
                )
        ax.set_yticks(ypos)
        ax.set_yticklabels([lbl for _, lbl in c4] if col_i == 0 else [""] * len(c4))
        ax.invert_yaxis()
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlim(-0.46, 0.12)
        if col_i == 1:
            ax.legend(frameon=False, loc="lower left")

    # Bottom row: Expanded E3 sample (≥1 prior record) — 3 contrasts
    c3 = [
        ("L1-L0", "L1 − L0\n(+ Geriatric state)"),
        ("L2-L1", "L2 − L1\n(+ 1 prior memory)"),
        ("L2-L0", "L2 − L0\n(Geriatric + 1 prior)"),
    ]
    for col_i, (coh, title) in enumerate([
        ("HRS", "C. HRS Expanded Cohort (≥1 Prior Record, n = 1,140)"),
        ("ELSA", "D. ELSA Expanded Cohort (≥1 Prior Record, n = 527)"),
    ]):
        ax = axes[1, col_i]
        df_src = e3_all[e3_all.cohort == coh]
        ypos = np.arange(len(c3))
        ax.axvline(0, color="#222222", lw=0.9, ls="--")
        ax.axhspan(0.5, 1.5, color="#EBF5FB", alpha=0.75, zorder=0)
        for fam, color, mk, dy in fams:
            for j, (ckey, _) in enumerate(c3):
                r = df_src[(df_src.family == fam) & (df_src.contrast == ckey) & (df_src.metric == "RMSE")].iloc[0]
                diff, lo, hi = float(r["difference"]), float(r["lower"]), float(r["upper"])
                ax.errorbar(
                    diff, j + dy, xerr=[[diff - lo], [hi - diff]],
                    fmt=mk, color=color, ecolor=color, elinewidth=1.3, capsize=2.8, markersize=5.5, zorder=4,
                )
        ax.set_yticks(ypos)
        ax.set_yticklabels([lbl for _, lbl in c3] if col_i == 0 else [""] * len(c3))
        ax.invert_yaxis()
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Paired ΔRMSE (Recall Points; Negative Favors Expanded Model)")
        ax.set_xlim(-0.46, 0.12)

    save_fig(fig, "Figure2_Four_Layer_Decomposition")


def make_figure3():
    """Fig 3: Cancer vs Matched Non-Cancer External Increments, Formal Cluster DID, and 2x2 Cross-Application."""
    did = pd.read_csv(RESULTS_DIR / "CANCER_VS_NONCANCER_DID_RECONCILED.csv")
    cross = pd.read_csv(RESULTS_DIR / "CROSS_POPULATION_APPLICATION_OLS.csv")

    fig = plt.figure(figsize=(14.0, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.15, 1.25])

    # Panel A: ELSA Cancer vs Non-Cancer external L2-L1 and L3-L2 (ΔRMSE & ΔMAE)
    ax0 = fig.add_subplot(gs[0, 0])
    sub = did[did.cohort == "ELSA"]
    rows_plot = [
        ("L2-L1", "RMSE", "OLS", "L2−L1 ΔRMSE (OLS)"),
        ("L2-L1", "RMSE", "ElasticNet", "L2−L1 ΔRMSE (EN)"),
        ("L2-L1", "RMSE", "XGBoost", "L2−L1 ΔRMSE (XGB)"),
        ("L2-L1", "MAE", "OLS", "L2−L1 ΔMAE (OLS)"),
        ("L2-L1", "MAE", "ElasticNet", "L2−L1 ΔMAE (EN)"),
        ("L2-L1", "MAE", "XGBoost", "L2−L1 ΔMAE (XGB)"),
        ("L3-L2", "RMSE", "OLS", "L3−L2 ΔRMSE (OLS)"),
        ("L3-L2", "RMSE", "ElasticNet", "L3−L2 ΔRMSE (EN)"),
        ("L3-L2", "RMSE", "XGBoost", "L3−L2 ΔRMSE (XGB)"),
    ]
    yp = np.arange(len(rows_plot))
    ax0.axvline(0, color="#222222", lw=0.9, ls="--")
    ax0.axhline(2.5, color="#CCCCCC", lw=0.7, ls=":")
    ax0.axhline(5.5, color="#CCCCCC", lw=0.7, ls=":")
    for j, (ck, mk, fam, _) in enumerate(rows_plot):
        r = sub[(sub.contrast == ck) & (sub.metric == mk) & (sub.family == fam)].iloc[0]
        # Cancer
        ax0.errorbar(
            r["cancer_diff"], j - 0.16,
            xerr=[[r["cancer_diff"] - r["cancer_lo"]], [r["cancer_hi"] - r["cancer_diff"]]],
            fmt="o", color=C_RED, ecolor=C_RED, elinewidth=1.2, capsize=2.4, markersize=4.8,
            label="ELSA Cancer (n=445)" if j == 0 else None,
        )
        # Non-cancer
        ax0.errorbar(
            r["noncancer_diff"], j + 0.16,
            xerr=[[r["noncancer_diff"] - r["noncancer_lo"]], [r["noncancer_hi"] - r["noncancer_diff"]]],
            fmt="s", color=C_NAVY, ecolor=C_NAVY, elinewidth=1.2, capsize=2.4, markersize=4.6,
            label="ELSA Non-Cancer (n=762)" if j == 0 else None,
        )
    ax0.set_yticks(yp)
    ax0.set_yticklabels([lbl for *_, lbl in rows_plot])
    ax0.invert_yaxis()
    ax0.set_xlim(-0.27, 0.08)
    ax0.set_xlabel("External Paired Error Change (Recall Points)")
    ax0.set_title("A. ELSA Cancer vs Matched Non-Cancer", loc="left", pad=8)
    ax0.legend(frameon=False, loc="lower left", fontsize=7.6)

    # Panel B: Formal Difference-in-Increments (Cancer − Non-Cancer) in ELSA
    ax1 = fig.add_subplot(gs[0, 1])
    did_rows = [
        ("L2-L1", "MAE", "OLS", "L2−L1 ΔMAE (OLS)"),
        ("L2-L1", "MAE", "ElasticNet", "L2−L1 ΔMAE (EN)"),
        ("L2-L1", "MAE", "XGBoost", "L2−L1 ΔMAE (XGB)"),
        ("L3-L1", "MAE", "OLS", "L3−L1 ΔMAE (OLS)"),
        ("L3-L1", "MAE", "ElasticNet", "L3−L1 ΔMAE (EN)"),
        ("L3-L1", "MAE", "XGBoost", "L3−L1 ΔMAE (XGB)"),
        ("L2-L1", "RMSE", "OLS", "L2−L1 ΔRMSE (OLS)"),
        ("L2-L1", "RMSE", "ElasticNet", "L2−L1 ΔRMSE (EN)"),
        ("L2-L1", "RMSE", "XGBoost", "L2−L1 ΔRMSE (XGB)"),
    ]
    yp1 = np.arange(len(did_rows))
    ax1.axvline(0, color="#222222", lw=0.9, ls="--")
    ax1.axhline(5.5, color="#CCCCCC", lw=0.7, ls=":")
    for j, (ck, mk, fam, _) in enumerate(did_rows):
        r = sub[(sub.contrast == ck) & (sub.metric == mk) & (sub.family == fam)].iloc[0]
        val, lo, hi = float(r["did_cancer_minus_noncancer"]), float(r["did_lo"]), float(r["did_hi"])
        col = C_RED if lo > 0 else C_SLATE
        ax1.errorbar(
            val, j, xerr=[[val - lo], [hi - val]],
            fmt="D", color=col, ecolor=col, elinewidth=1.3, capsize=2.6, markersize=5.0,
        )
    ax1.set_yticks(yp1)
    ax1.set_yticklabels([lbl for *_, lbl in did_rows])
    ax1.invert_yaxis()
    ax1.set_xlim(-0.08, 0.275)
    ax1.set_xlabel(r"DID: $\Delta_{\mathrm{Cancer}} - \Delta_{\mathrm{Non\text{-}Cancer}}$" + "\n(>0 Indicates Attenuated Gain in Cancer)")
    ax1.set_title("B. Cluster-Bootstrap Difference-in-Increments", loc="left", pad=8)

    # Panel C: 2x2 Cross-Population Model Application (OLS RMSE across L0..L3)
    ax2 = fig.add_subplot(gs[0, 2])
    layers = ["L0", "L1", "L2", "L3"]
    xl = np.arange(4)
    styles = [
        ("HRS_cancer_to_ELSA_cancer", "Train: HRS Cancer → Eval: ELSA Cancer", C_RED, "-", "o"),
        ("HRS_noncancer_to_ELSA_cancer", "Train: HRS Non-Cancer → Eval: ELSA Cancer", C_ORANGE, "--", "^"),
        ("HRS_noncancer_to_ELSA_noncancer", "Train: HRS Non-Cancer → Eval: ELSA Non-Cancer", C_NAVY, "-", "s"),
        ("HRS_cancer_to_ELSA_noncancer", "Train: HRS Cancer → Eval: ELSA Non-Cancer", C_BLUE, "--", "d"),
    ]
    for dkey, lbl, col, ls, mk in styles:
        vals = [
            float(cross[(cross.direction == dkey) & (cross.layer == l) & (cross.metric == "RMSE")]["estimate"].iloc[0])
            for l in layers
        ]
        ax2.plot(xl, vals, color=col, ls=ls, marker=mk, lw=1.7, markersize=5.5, label=lbl)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(["L0\n(Memory)", "L1\n(+Geriatric)", "L2\n(+1 Prior)", "L3\n(+Slope)"])
    ax2.set_ylim(2.81, 3.17)
    ax2.set_ylabel("External RMSE in ELSA (Recall Points)")
    ax2.set_title("C. 2×2 Cross-Population Application (OLS)", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.5)

    save_fig(fig, "Figure3_Cancer_vs_NonCancer_Comparator")


def make_figure4():
    """Fig 4: (A) External CITL calibration shift L0->L3; (B) Upgraded IPW sensitivity with 2,000 bootstrap CIs; (C) Secondary decline."""
    elsa_ols = pd.read_csv(E_EXPANSION / "07_EXTERNAL_PAIRED_INCREMENTAL_RESULTS.csv")
    e3_ols = pd.read_csv(E_EXPANSION / "E3_PAIRED_RESULTS.csv")
    ipw = pd.read_csv(RESULTS_DIR / "IPW_UPGRADED_ELSA_PAIRED_CIS.csv")

    fig = plt.figure(figsize=(13.8, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.3, 1.05])

    # Panel A: External CITL across L0 -> L3 in ELSA Cancer (Common n=445 and E3 n=527)
    ax0 = fig.add_subplot(gs[0, 0])
    # Extract absolute CITL for L0, L1, L2, L3 from elsa_ols contrasts
    citl_c = [
        float(elsa_ols[(elsa_ols.contrast == "L1-L0") & (elsa_ols.metric == "CITL")]["base"].iloc[0]),
        float(elsa_ols[(elsa_ols.contrast == "L1-L0") & (elsa_ols.metric == "CITL")]["expanded"].iloc[0]),
        float(elsa_ols[(elsa_ols.contrast == "L2-L1") & (elsa_ols.metric == "CITL")]["expanded"].iloc[0]),
        float(elsa_ols[(elsa_ols.contrast == "L3-L2") & (elsa_ols.metric == "CITL")]["expanded"].iloc[0]),
    ]
    e3_e = e3_ols[e3_ols.cohort == "ELSA"]
    citl_e3 = [
        float(e3_e[(e3_e.contrast == "L1-L0") & (e3_e.metric == "CITL")]["base"].iloc[0]),
        float(e3_e[(e3_e.contrast == "L1-L0") & (e3_e.metric == "CITL")]["expanded"].iloc[0]),
        float(e3_e[(e3_e.contrast == "L2-L1") & (e3_e.metric == "CITL")]["expanded"].iloc[0]),
    ]
    ax0.axhline(0, color="#222222", lw=0.9, ls="--")
    ax0.plot(range(4), citl_c, color=C_NAVY, marker="o", lw=1.8, markersize=6, label="Common ELSA (n=445)")
    ax0.plot(range(3), citl_e3, color=C_TEAL, marker="s", ls="--", lw=1.8, markersize=6, label="Expanded E3 ELSA (n=527)")
    ax0.set_xticks(range(4))
    ax0.set_xticklabels(["L0", "L1", "L2", "L3"])
    ax0.set_ylim(-0.18, 0.39)
    ax0.set_ylabel("Calibration-in-the-Large (Obs − Pred)")
    ax0.set_xlabel("Predictor Layer (OLS)")
    ax0.set_title("A. External Mean Calibration Shift", loc="left", pad=8)
    ax0.legend(frameon=False, loc="upper right", fontsize=7.6)

    # Panel B: Upgraded IPW sensitivity with 2,000 bootstrap CIs (Unweighted vs IPW-M0 vs IPW-L3)
    ax1 = fig.add_subplot(gs[0, 1])
    ipw_items = [
        ("Unweighted", None, None, "OLS", "L2-L1", "L2−L1: Unweighted (OLS)"),
        ("IPW-M0 (uncapped)", "L1", "uncapped", "OLS", "L2-L1", "L2−L1: IPW-M0 uncapped"),
        ("IPW-L3 (uncapped)", "L3", "uncapped", "OLS", "L2-L1", "L2−L1: IPW-L3 uncapped"),
        ("IPW-L3 (5–95% cap)", "L3", "cap_5_95", "OLS", "L2-L1", "L2−L1: IPW-L3 5–95% cap"),
        ("Unweighted", None, None, "OLS", "L3-L2", "L3−L2: Unweighted (OLS)"),
        ("IPW-L3 (uncapped)", "L3", "uncapped", "OLS", "L3-L2", "L3−L2: IPW-L3 uncapped"),
        ("IPW-L3 (uncapped)", "L3", "uncapped", "OLS", "L3-L1", "L3−L1: IPW-L3 OLS"),
        ("IPW-L3 (uncapped)", "L3", "uncapped", "ElasticNet", "L3-L1", "L3−L1: IPW-L3 Elastic Net"),
        ("IPW-L3 (uncapped)", "L3", "uncapped", "XGBoost", "L3-L1", "L3−L1: IPW-L3 XGBoost"),
    ]
    yp = np.arange(len(ipw_items))
    ax1.axvline(0, color="#222222", lw=0.9, ls="--")
    ax1.axhline(3.5, color="#CCCCCC", lw=0.7, ls=":")
    ax1.axhline(5.5, color="#CCCCCC", lw=0.7, ls=":")
    for j, (_, spec, sch, fam, ck, lbl) in enumerate(ipw_items):
        if spec is None:
            r = elsa_ols[(elsa_ols.contrast == ck) & (elsa_ols.metric == "RMSE")].iloc[0]
            col = C_SLATE
        else:
            r = ipw[(ipw.ipw_spec == spec) & (ipw.weight_scheme == sch) & (ipw.family == fam) & (ipw.contrast == ck) & (ipw.metric == "RMSE")].iloc[0]
            col = C_TEAL if ck == "L2-L1" else (C_ORANGE if ck == "L3-L2" else C_NAVY)
        d, lo, hi = float(r["difference"]), float(r["lower"]), float(r["upper"])
        ax1.errorbar(d, j, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=1.25, capsize=2.5, markersize=4.8)
    ax1.set_yticks(yp)
    ax1.set_yticklabels([x[-1] for x in ipw_items])
    ax1.invert_yaxis()
    ax1.set_xlim(-0.22, 0.08)
    ax1.set_xlabel("External ΔRMSE (95% Bootstrap CI)")
    ax1.set_title("B. History-Augmented IPW Sensitivity", loc="left", pad=8)

    # Panel C: Secondary 2-point decline binary endpoint (HRS internal vs ELSA external AUROC & Brier Δ)
    ax2 = fig.add_subplot(gs[0, 2])
    bin_items = [
        ("HRS EN ΔAUROC", 0.0224, 0.0062, 0.0383, C_NAVY),
        ("HRS XGB ΔAUROC", 0.0255, 0.0064, 0.0428, C_NAVY),
        ("ELSA EN ΔAUROC", 0.0002, -0.0253, 0.0256, C_RED),
        ("ELSA XGB ΔAUROC", -0.0076, -0.0361, 0.0205, C_RED),
        ("HRS EN ΔAP", 0.0269, 0.0006, 0.0519, C_TEAL),
        ("HRS XGB ΔAP", 0.0370, 0.0071, 0.0630, C_TEAL),
        ("ELSA EN ΔAP", -0.0403, -0.0747, 0.0033, C_ORANGE),
        ("ELSA XGB ΔAP", -0.0334, -0.0726, 0.0082, C_ORANGE),
    ]
    yb = np.arange(len(bin_items))
    ax2.axvline(0, color="#222222", lw=0.9, ls="--")
    ax2.axhline(3.5, color="#CCCCCC", lw=0.7, ls=":")
    for j, (lbl, d, lo, hi, col) in enumerate(bin_items):
        ax2.errorbar(d, j, xerr=[[d - lo], [hi - d]], fmt="s", color=col, ecolor=col, elinewidth=1.25, capsize=2.5, markersize=4.6)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in bin_items])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.085, 0.075)
    ax2.set_xlabel("Paired M1 − M0 Gain (>0 Favors M1)")
    ax2.set_title("C. Secondary ≥2-Point Decline Endpoint", loc="left", pad=8)

    save_fig(fig, "Figure4_Calibration_IPW_and_Secondary")


if __name__ == "__main__":
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    print("ALL 4 PUBLICATION FIGURES GENERATED.", flush=True)
