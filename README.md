# Incremental Predictive Value of Earlier Memory Assessments for Future Memory in Older Adults Reporting Cancer: Model Development in HRS and External Evaluation in ELSA

Reproducible analysis code for:

> Zeng S†, Chen Y†, Zhang X*, Wang B*. **Incremental Predictive Value of Earlier Memory Assessments for Future Memory in Older Adults Reporting Cancer: Model Development in HRS and External Evaluation in ELSA**.  
> The First Affiliated Hospital of Zhejiang Chinese Medical University (Zhejiang Provincial Hospital of Chinese Medicine), Hangzhou, China.  
> †Co-first authors. *Co-corresponding authors: Binbin Wang (`wbbwz@163.com`), Xinran Zhang (`202012211504005@zcmu.edu.cn`).

## Study Overview

This repository provides complete reproducible code evaluating the incremental predictive value of longitudinal memory history beyond current cognitive and geriatric assessment in older adults reporting cancer, developed in the Health and Retirement Study (HRS, USA) and externally evaluated without recalibration in the English Longitudinal Study of Ageing (ELSA, England).

Key analytical modules included in this release:
1. **Core V5 pipeline (`src/analysis/`, `run_pipeline.py`)**: Raw-data harmonization, strict temporal feature construction, OLS (2,000 × 1,000 two-stage optimism-corrected bootstrap), Elastic Net, and XGBoost nested cross-validation, locked ELSA external evaluation, secondary ≥2-point recall decline classification, calibration, decision curve analysis, and synthetic unit tests.
2. **Four-layer incremental decomposition & expanded one-record cohort E3 (`src/expansion_4layer/`)**: Decomposes historical memory into `L0` (current memory alone), `L1` (current geriatric health), `L2` (+ nearest prior memory score), and `L3` (+ multiyear memory slope), and audits eligibility expansion from ≥2 to ≥1 prior assessments (HRS n = 1,140; ELSA n = 527).
3. **Revision extensions (`src/revision_20261211/`)**:
   - `01_upgraded_ipw_and_e3_ml.py`: History-augmented inverse-probability-weighted (IPW-L3 vs IPW-M0) attrition sensitivity with 2,000 eligible-cohort bootstrap resamples refitting observation models inside every draw, plus E3 Elastic Net and XGBoost nested cross-validation.
   - `02_noncancer_comparator.py`: 2:1 risk-set matched non-cancer comparator in HRS (n = 1,794 observed) and ELSA (n = 762 observed) without look-ahead bias, participant-ID-clustered bootstrap difference-in-increments (`Δ_cancer − Δ_non-cancer`), and 2×2 cross-population OLS application.
   - `06_final_audit_and_reconcile.py`: Exact `<1e-9` locked-model reconciliation for ELSA cancer and matched non-cancer across OLS, Elastic Net, and XGBoost; symmetric history-augmented IPW-L3 sensitivity on both eligible ELSA cohorts (2,000 participant-ID-clustered draws refitting both observation models); disjoint overlap-excluded sensitivity (n = 694 vs 445); and 200-draw `n = 961` training-sample-size-matched OLS sensitivity.
   - `03_generate_figures.py`: Publication-ready 600 DPI PNG and vector PDF figure generation.
   - `07_build_tripod_ai_checklist.py`: TRIPOD+AI reporting checklist helper script.
4. **Full-precision OLS parameters (`model_parameters/`)**:
   - `LOCKED_HRS_OLS_COEFFICIENTS.csv` and `LOCKED_HRS_IMPUTATION_VALUES.csv`: Full double-precision primary HRS OLS regression coefficients (L0–L3) and fixed training imputation parameters corresponding to Online Resource 1, Supplementary Table S25.

## Data Access & Compliance

No licensed individual-level HRS or ELSA records, participant predictions, or fitted binary model artifacts are distributed in this archive. Users must obtain licensed data directly from:
- **HRS**: [Health and Retirement Study Data Portal](https://hrs.isr.umich.edu/) (RAND HRS Longitudinal File 1992–2022 V1, Harmonized HRS D, and Core wave files)
- **ELSA**: [UK Data Service Study Number 5050](https://ukdataservice.ac.uk/) (Harmonized ELSA and Wave 1–10 Core/End-of-Life files)

See `docs/DATA_REQUIREMENTS.md`, `docs/INPUT_FILES.csv`, and `docs/VARIABLE_MAPPING.csv` for exact file and variable provenance.

## Quick Start

```bash
python -m pip install -r requirements.txt
# Run synthetic verification checks (no licensed data required)
python -B run_pipeline.py synthetic --output outputs/synthetic
# After configuring local paths to licensed HRS/ELSA data in config.local.json:
python -B run_pipeline.py check --config config.local.json
python -B run_pipeline.py full --config config.local.json --output outputs/full_run
```

## License

Released under the [MIT License](LICENSE).
