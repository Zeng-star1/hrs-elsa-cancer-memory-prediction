# Execution order and outputs

The unified launcher sets `HRS_ELSA_RAW`, `HRS_ELSA_ANALYSIS`, `HRS_ELSA_REPORT`, thread limits and package-local temporary/font-cache directories. Always use it for normal runs. Relative configuration paths resolve from the package, not the current shell directory.

| Order | Program | Main outputs under the configured output directory |
|---|---|---|
| 1 | `src/analysis/01_reconstruct_and_audit.py` | `analysis/qa/CORRECTED_COHORT_QA.json`; temporal summaries |
| 2 | `02_continuous_ml.py ElasticNet` | HRS internal performance/increments; new locked EN states |
| 3 | `02_continuous_ml.py XGBoost` | HRS internal performance/increments; new locked XGB states |
| 4 | `03_binary.py` | nested HRS binary results; four fitted states and lock; ELSA metrics, increments, DCA and endpoint identity |
| 5 | `04_ols_adapter_qa.py` | synthetic and actual-HRS numerical equivalence, including 1000 shared inner draws |
| 6 | `06_ols_synthetic_stability.py` | four bounded synthetic stability experiments (not coverage certification) |
| 7 | launcher `bind_ols` | version binding of newly generated validation evidence |
| 8 | `05_ols_two_stage.py` | OLS point estimates, 2000 outer checkpoints, paired intervals, coefficient-only final states |
| 9 | `07_continuous_external.py` | fixed-HRS-model ELSA metrics, calibration and missing-predictor sensitivity |
| 10 | `08_attrition.py` | cohort-specific observation models, weight diagnostics, weighted sensitivity |
| 11 | `10_postfit_checks.py` | finite metrics and fitted-state metadata checks; historical V3 preservation not applicable in the portable package |
| 12 | `11_binary_warning_replay.py` | repeat elastic-net selection diagnostics; does not replace reported models |
| 13 | `12_selection_convergence.py` | observation-model convergence and weight replay |
| 14 | `src/reporting/collect_sources.py` | characteristics, observation categories, endpoint audit, ROC/PR coordinates |
| 15 | `src/reporting/displays.py` | 6 figures × PNG/PDF/SVG/preview, 20 CSV/HTML tables, layout QA |
| 16 | launcher `compare_tables` | all 20 tables compared with reference values (teacher package) |

`analysis` runs steps 1–14; `full` also runs 15 and, when reference tables are supplied,16. Without references it records comparison as unavailable and still completes analysis and drawing. To draw after an `analysis` run, use the same output path:

```powershell
python -B run_pipeline.py draw --config config.local.json --output outputs/analysis_run
```

Use exact directories corresponding to your `--output` value. The scientific calculations are the same whether called through `analysis` or `full`. `figures` instead copies only supplied aggregate references to a new output and executes steps 15–16: it does not reproduce steps 1–14.

Completed stages stop on accidental rerun. For an interrupted OLS computation only, a knowledgeable user may preserve that run, restore the three path variables, `PYTHONPATH` to `src/analysis`, and execute `src/analysis/05_ols_two_stage.py`. Its checkpoint bindings must match. Do not remove completion locks or mix checkpoints, evidence and models from different runs. No automatic restart/delete/overwrite command is provided.

Manuscript editing, Crossref queries, Word/PDF manuscript export and editorial freeze are outside this scientific code package. All numerical table sources and final scientific displays are included. Publication document layout does not change scientific results.
