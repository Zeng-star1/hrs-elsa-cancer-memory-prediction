# Licensed input data

Raw data are not included. Investigators must obtain the relevant HRS, Gateway harmonized and ELSA/UK Data Service releases under their own permissions. The pipeline does not download or redistribute them.

`INPUT_FILES.csv` lists the 26 files selected by the retained executed input resolution rules, with byte sizes and SHA-256 fingerprints. The configured `raw_root` must contain the relative paths in that table. File hashes identify exact inputs, not permission to share them. An exact filename from another release does not guarantee identical contents.

Required groups:

- HRS RAND Longitudinal `randhrs1992_2022v1.dta`.
- Harmonized HRS `H_HRS_d.dta` (direct three-level education).
- HRS Core ZIP distributions for 2004 through 2020, every two years. Keep their original nested data/Stata archive structures; the loader reads selected fields in memory.
- Harmonized HRS End of Life `GH_HRS_EOL_b.dta`.
- Harmonized ELSA `gh_elsa_h.dta`, ELSA wave-3 health mapping file, source resolver files for waves 1–9, and four ELSA EOL support files.

No Tracker export or original R schema-preflight output is required by this final pipeline. The loader contains a documented RAND education fallback requiring the official `HRS/98_Official_Code/H_HRS_long.do`; exact reproduction here requires the actually used harmonized education file instead, so the optional fallback is not used as a silent substitute.

ELSA wave files: historical `source_file_for_wave` first prefers filenames containing `core`, then takes the first lexically sorted `wave_{wave}_*.dta`. This is an inherited rule, not a claim that all candidates are equivalent. The selected wave-6 file in this run is the cortisol-named archive; the harmonized dataset supplies core analytic variables and this auxiliary lookup is retained exactly as executed. Extra or differently named files can change selection. Compare the exact manifest, and inspect this rule during review rather than replacing it without documenting an analysis amendment.

Full exact reproduction requires EOL support files even though historical low-level code tolerates their absence; otherwise observation-category displays can silently change. The portable preflight deliberately stops when any recorded required input is absent.

Raw file verification checks filenames, sizes and optionally hashes; it does not establish field-level measurement invariance. Reconstruction additionally checks corrected cohort and event denominators, predictor order, missingness, timing and integer endpoints. Individual keys, feature rows, probabilities and split assignments are not written by supported analysis entry points. Fitted states stay in local ignored outputs; do not upload those directories.
