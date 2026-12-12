# Authorized eligibility-implementation correction

Date: 12 October 2026. This is a separate corrective reanalysis, not a new topic or an untouched external validation.

The user explicitly agreed to correct eligibility and rerun affected HRS models, ELSA external evaluation and the originally planned secondary binary analysis. This supersedes the earlier no-refit/no-new-prediction restriction only for this new branch. Original numbered files, saved models, figures and V3 remain unchanged.

## Frozen scientific scope

- Fix precisely the score-truthiness count in source26 to count nonmissing valid direct memory scores; valid zero remains valid. Do not lower the requirement of two observations.
- Preserve cancer phenotype, landmark, age criterion, direct next-wave continuous outcome, M0/M1 variables, preprocessing recipe, OLS/elastic-net/XGBoost families, grids, seeds, repeated/nested validation and sensitivity definitions.
- Candidate denominators from prior diagnostic: HRS eligible1349/observed961; ELSA eligible643/observed445. Reconstruct and verify before adopting. Determine actual secondary event counts without forcing historical338/166.
- Keep numeric binary thresholds at the historical prespecified HRS−1.59915 and ELSA−1.61384. Do not optimize or redefine the endpoint using corrected-cohort SD. Verify integer scores and exact threshold identity again.
- Continuous final hyperparameters follow original80's HRS outer-fold modal selection with its tie rules; secondary binary final hyperparameters follow original102's separate full-HRS five-fold selection. Never carry old selected settings into the new fit merely because they were frozen previously.
- OLS corrected point and interval must target the same estimator: paired two-stage bootstrap, inner1000/outer2000, point seed20261010, outer seed2026101201. Any computational equivalence optimization must pass tests. No significance-based changes or failed-draw removal.
- Preserve original conditional OOF uncertainty labeling for EN/XGBoost. External evaluation uses only HRS-fitted transformations; no ELSA tuning/recalibration. Old external results have already been seen; disclose that this is a corrective reanalysis, not a fresh validation dataset.
- Persist new continuous AND binary fitted states, preprocessing, exact final settings, software/source hashes and aggregate checkpoints. No participant records, IDs, split-membership arrays or participant predictions are written or returned. Local in-memory predictions are authorized for the reanalysis.

## Execution and integrity

All new files stay in this E-drive directory. Existing source is imported read-only; the exact one-line eligibility correction is explicitly recorded by the adapter. Original engines' main functions are not invoked because they contain historical hard-coded counts and output destinations. New wrappers call their unchanged fitting/metric routines and write only here.

Stages: source/hash guard and synthetic definition tests; corrected aggregate reconstruction and temporal/sample-feasibility check; production adapters and OLS tests; HRS-only fitting/locking; external and secondary/sensitivity evaluation; results reconciliation, independent review, and updated manuscript displays. Failure gates stop the affected stage, not silently change its method.

No submission or clinical-use approval is implied. Authorship, ethics/funding declarations and human source verification remain separate author responsibilities.
