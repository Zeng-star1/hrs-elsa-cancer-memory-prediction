# Figure legends — major revision V4

## Figure 1. Outcome observation and assessment timing in the corrected cohorts

(A) Direct next-wave memory was observed in 961/1349 HRS and445/643 ELSA landmark-eligible participants. The remainder includes several distinct observation states. (B) Counts and percentages of all eligible participants in the original observation-support categories. Additional end-of-life support does not establish that death occurred before the scheduled next-wave assessment; death timing was not newly adjudicated. (C) Medians and interquartile ranges of measured calendar-month intervals among outcome-observed participants: first-to-last qualifying earlier assessment span, last qualifying earlier assessment to landmark L, and L to next-wave outcome. Gray circles denote HRS and blue squares ELSA. Horizontal intervals are interquartile ranges, not confidence intervals. Full ranges and history counts appear in Supplementary Table S12. Sources: corrected cohort reconstruction and unchanged date/observation classification routines.

Alt text: Cohort retention bars, a grayscale table of non-observation states, and assessment timing summaries show substantial outcome non-observation and a median next-wave interval of24 months in both cohorts.

## Figure 2. External continuous-memory calibration and prediction error

ELSA n=445. (A–C) Observed versus predicted mean next-wave memory in ten prediction-quantile bins for OLS, elastic net and XGBoost. The dotted line is equality. Bin averages illustrate calibration without representing individual prediction accuracy. (D–F) RMSE with95% percentile intervals from2000 participant bootstrap resamples conditional on fixed corrected HRS models. Gray dashed lines/circles denote M0 and blue solid lines/squares M1. Memory and RMSE use the0–20 recall scale. Sources: CONTINUOUS_CALIBRATION_BINS.csv and CONTINUOUS_ELSA_EXTERNAL.csv.

Alt text: Three binned calibration plots compare M0 and M1, followed by error estimates with uncertainty. Both layers broadly track the equality line; M1 has slightly lower RMSE point estimates.

## Figure 3. External incremental performance by outcome and model family

ELSA n=445. Points and95% paired participant-bootstrap intervals show M1 minus M0 on separate native metric axes. (A–C) Primary continuous memory: RMSE, MAE and R². (D–F) Secondary decline endpoint: AUROC, average precision (reported as AUPRC), and Brier score. Lower RMSE/MAE/Brier and higher R²/AUROC/average precision favor M1. All displayed paired intervals include zero. The families share the same external participants; they are not independent replications. Intervals are conditional on the corresponding corrected HRS models. Sources: CONTINUOUS_ELSA_INCREMENT.csv and BINARY_INCREMENT.csv.

Alt text: Continuous point increments are favorable but uncertain; secondary binary increments are largely unfavorable or near zero, with all intervals crossing zero.

## Supplementary Figure S1. Decision curves for the secondary decline endpoint

(A–D) Net benefit of M0, M1, assessing all, and assessing none. (E–H) Paired M1 minus M0 net benefit with pointwise95% bootstrap intervals. Columns show HRS elastic-net logistic, HRS XGBoost classification, ELSA elastic-net logistic and ELSA XGBoost classification. HRS uses averaged OOF probabilities (n=961); ELSA uses fixed-model external probabilities (n=445). Lines connect the nine evaluated thresholds0.10–0.50 in0.05 increments; no new threshold was optimized. The illustrative action is closer cognitive reassessment, not cancer-treatment selection. The displayed benefit depends on those unvalidated decision assumptions. Sources: corrected BINARY_DCA.csv; full coordinates and intervals in Supplementary Table S6.

Alt text: HRS paired curves are generally favorable; ELSA paired differences vary with threshold and their intervals include zero. Default strategies are shown in each absolute net-benefit panel.

## Supplementary Figure S2. Predictor-missingness sensitivity for external continuous increments

Primary HRS-derived imputation and ELSA-local predictor-only imputation retain445 participants; the common complete-predictor set retains412. Panels show paired RMSE, MAE and R² increments, with95% participant-bootstrap intervals conditional on the fixed corrected HRS models. Gray circles, blue squares and orange triangles denote the three strategies. Local imputation uses predictors only and does not use the outcome. The choice of strategy was not optimized by these comparisons. Source: CONTINUOUS_MISSINGNESS_INCREMENT.csv. Observation-weight ESS is reported separately in Supplementary Table S5a.

Alt text: Three scenarios yield similar favorable continuous point increments, with broad overlapping intervals. Legends sit in a dedicated margin above the panels.

## Supplementary Figure S3. External ROC and precision–recall curves for secondary decline

ELSA n=445,161 events. (A–B) ROC curves for elastic-net logistic and XGBoost classification; the diagonal is the no-discrimination reference. (C–D) Precision–recall curves; the horizontal reference is the observed event fraction161/445. Gray dashed lines denote M0 and blue solid lines M1. These display coordinates were regenerated locally from the persisted corrected HRS binary models, without fitting or tuning; AUROC and average precision match the corrected primary external results to numerical tolerance. Probabilities and probability-threshold coordinates were not exported. Displayed AUPRC values are sklearn average precision, not trapezoidal integration of the drawn line. Each panel reports M0 and M1 metric estimates with their existing 95% percentile confidence intervals from 2,000 ELSA participant bootstrap resamples conditional on fixed HRS models. ROC panels report AUROC; PR panels report average precision. These are confidence intervals for scalar metrics, not confidence bands for the curves. No new intervals, curve bands or optimal cutpoints were estimated. These absolute discrimination plots do not establish incremental benefit. Source: EXTERNAL_BINARY_CURVES.csv; absolute metrics and intervals in Supplementary Table S10.

Alt text: M0 and M1 ROC curves nearly coincide; M1 offers no consistent advantage in the precision–recall plots, especially at lower recall.
