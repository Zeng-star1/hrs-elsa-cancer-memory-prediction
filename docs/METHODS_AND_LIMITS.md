# Scientific recipe and interpretation

Population: direct, non-proxy, cancer-negative baseline followed by a first accepted direct positive report, age at least 65, valid landmark memory and at least two valid pre-landmark direct memory measurements. HRS baseline wave 6, reports waves 7–14 and next-wave support through 15; ELSA baseline wave 1, reports 2–9 with support through 10. L is a cancer-report interview, not clinical diagnosis or treatment initiation. Valid zero memory counts as a measurement; missing numeric values do not.

Expected eligible/observed/events: HRS 1349/961/335; ELSA 643/445/161. Complete-predictor n=959 and 412. Outcome missingness is not filled. Both layers use the same observed participants.

M0: age, male sex, three-level education, landmark memory, fair-or-worse self-rated health, any mobility difficulty, CES-D 0–8, six-domain multimorbidity count. M1 adds nearest pre-L memory and least-squares pre-L memory slope per calendar month. Eight/ten named predictors correspond to nine/eleven encoded terms, excluding intercept. No univariable or standalone LASSO feature selection.

Continuous: OLS, elastic net, XGBoost regression. Binary: elastic-net logistic and XGBoost classification. Train-only medians for continuous values and modes for binary/education; EN continuous standardization. Final HRS preprocessing is transported unchanged. Do not clip continuous predictions to 0–20.

Repeated nested CV: outer fivefold × three repeats, inner fivefold. CV base seed 20261012, with original repeat/fold-derived seeds. Binary uses shuffled KFold, not StratifiedKFold. EN mixing grid {0,.25,.5,.75,1} ×30 geometric penalty ratios 1–1e-4. XGB grid depth{1,2}, learning rate{.03,.07}, min child weight{1,5}, subsample{.8,1}, column subsample{.8,1}, estimators{200,400}:64 settings, reg_lambda=1,gamma=0. Continuous XGB inner training has an additional 80:20 early-stop split, patience30; outer/final refits and binary XGB do not use it.

Final continuous settings use modal outer-fold selections and original ties; final binary settings use separate full-HRS fivefold tuning. Settings are recomputed from HRS during full execution, not selected by comparing ELSA results. Exact final settings and preprocessing are generated in local model metadata/locks before their external evaluation.

OLS point: 1000 inner bootstrap optimism correction. Interval: 2000 outer participant samples, each repeating the complete1000-inner estimator. Paired sampling across M0/M1. Point seed20261010, outer SeedSequence2026101201. SVD cutoff1e-15; rank/nonfinite failures stop rather than delete/retry draws. Other internal ML intervals condition on averaged OOF predictions (continuous1000 paired draws; binary2000); external intervals use2000 paired participant samples conditional on fixed HRS models. These uncertainty targets differ.

Continuous metrics: RMSE, MAE, R², mean observed-minus-predicted (CITL), calibration slope. Binary: AUROC, sklearn average precision (reported AUPRC), Brier. AP is not trapezoidal integration of the displayed PR line. Delta=M1−M0; lower errors/Brier and higherR²/AUROC/AP favorM1. Calibration deltas require proximity to ideal, not just sign. No simultaneous/multiplicity-adjusted inference.

Binary labels: fixed thresholds−1.59915 and−1.61384. Integer score differences make both delta≤−2. These operational labels are neither dementia diagnoses nor validated patient-important change thresholds. DCA evaluates nine original thresholds .10–.50 by .05 for illustrative closer reassessment, without cutpoint optimization or demonstrated clinical implementation benefit.

Sensitivity: ELSA predictor-only local imputation, common complete cases, cohort-specific observation models with uncapped/1–99%/5–95% normalized weights. HRS weighted fitted predictions are apparent sensitivity, not internal validation. Weighting does not identify cognition after death or remove unmeasured selection. Death-support categories were not readjudicated for interval-specific death timing.

The original study had a Boolean-truthiness eligibility defect and misaligned OLS uncertainty. This package preserves the scientific correction and documents its chronology; historical ELSA outcomes had already been seen. It is not an untouched new external cohort. Mechanical packaging does not erase this limitation.

Formal conclusion: internal increments are favorable; nine external continuous paired intervals include zero; binary increments are NOT_REPLICATED. Software labels retained in old engine return values are not independent replication or evidence grades. No clinical deployment, equivalence or proven absence of benefit is established.
