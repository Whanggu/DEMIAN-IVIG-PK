# DEMIAN: early IVIG pharmacokinetics and outcome in Guillain–Barré syndrome

Analysis code for the manuscript "Early serum immunoglobulin G pharmacokinetics after intravenous immunoglobulin as prognostic biomarkers in axonal and demyelinating Guillain–Barré syndrome: a prospective multicenter cohort study" (DEMIAN).

**The manuscript uses the v1 scripts (`run_all.py` and related) with the v1 visit labels, archived as v1.1.0.** The v2 scripts (`analysis_v2.py` and related, release v2.0.0) are an alternative analysis that relabels the visits from the case report form schedule; they are not used in the manuscript and are kept pending verification of the visit time points against source records.

## Data

Participant data are **not** included in this repository. De-identified data are available from the corresponding author on reasonable request, subject to approval by the institutional review boards of the participating centres.

The code expects two de-identified input files:

| File | Content |
| --- | --- |
| main workbook (`.xlsx`, sheet `data`) | one row per patient: study code (`id`), diagnoses (`dx1`, `dx2` = final review), age, sex, weight, antecedent events, MRC sum score (`mrc_a`–`mrc_e`), GBS disability score (`gds_a`–`gds_e`), serum IgG (`igg_pre`, `igg_d5`, `igg_w2`, `igg_w4`), albumin, PKSolver output (`xls_*`) |
| supplement (`.csv`) | interim (2018) diagnosis (`C_diagnosis`), onset-to-IVIG interval in days, co-treatments |

Time points as used in the manuscript (v1 scripts): a = admission, b = nadir, c = 4–8 weeks, d = 3 months, e = 6–12 months. "N/D" entries are treated as missing.

The v2 scripts instead follow the visit schedule of the case report form (RIdIN-GBS, Form B): a = admission (week 0), b = week 1, c = week 2, d = weeks 4–8, e = weeks 12–24.

## Alternative analysis in v2 (not used in the manuscript)

- Visits a–e relabelled as above; nadir = worst value at admission, week 1 or week 2 (lowest MRCSS, highest GDS).
- Primary outcome: change in MRCSS from nadir to weeks 4–8; inability to walk (GDS ≥ 3) at weeks 4–8 as the main secondary outcome; weeks 12–24 as sensitivity analyses.
- Primary severity covariate: admission MRCSS (available at day 5); nadir severity as a sensitivity analysis.
- Day-5 (ΔIgG5) and day-14 (ΔIgG14) increments compared for walking in the same patients with identical adjustment sets (Firth regression, penalised profile-likelihood confidence intervals).
- Apparent half-life only from patients with all three post-infusion samples; a day-28 IgG below half the pre-treatment level is set to missing.
- Multiple imputation seed 20261220; missing-not-at-random shifts of −10, −5, +5 and +10 points.

## Running

v2 (alternative analysis):

```
pip install -r requirements.txt
python analysis_v2.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
python analysis_v2_supp.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
python sensitivity_impute_igg_v2.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
python compare_gbs_mfs_v2.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
```

Outputs: `results_v2.json`, `table1_v2.csv`, `tableS8_ig_missing.csv`, `tableS9_outcome_missing.csv`, `results_v2_supp.json`, `sensitivity_impute_igg_v2.json`, `tableS7_v2.csv`, `gbs_vs_mfs_adjusted_v2.json`.

v1 (analysis used in the manuscript):

```
pip install -r requirements.txt
python run_all.py --main <main.xlsx> --supplement <supplement.csv> --out outputs
```

Outputs: `table1.csv`, `results.json` (all model estimates, including multiple imputation), `figure2.png`.

## Contents

- `demian/prepare.py`: derived variables, subtype classification, half-life calculation (log-linear regression on days 5/14/28, as in PKSolver non-compartmental analysis; baseline-corrected version subtracts the pre-treatment IgG).
- `demian/models.py`: OLS with HC3 standard errors, Firth-penalised logistic regression, multiple imputation by chained equations (statsmodels `MICEData`, predictive mean matching, m = 50, seed 20261203) with Rubin's rules and delta-adjusted missing-not-at-random sensitivity analyses.
- `run_all.py`: all primary, secondary, sensitivity, exploratory and post hoc analyses, Table 1 and Figure 2.
- `sensitivity_impute_igg.py`: sensitivity analysis in all 93 patients with missing IgG values multiply imputed and PK parameters derived from each completed profile.
- `analysis_v2.py`: v2 primary, secondary, sensitivity and post hoc analyses, Table 1, Tables 2–3 and Supplementary Tables S8–S9.
- `analysis_v2_supp.py`: Supplementary Tables S1, S2 and S6 (v2).
- `sensitivity_impute_igg_v2.py`: Supplementary Table S5 (v2).
- `compare_gbs_mfs_v2.py`: Supplementary Table S7 (v2).
- `addendum_v1_same_sample.py`: manuscript Table 3 (day-5 and 2-week increments and walking in the same patients) and half-lives from three post-infusion samples, with the v1 visit labels.
  `python addendum_v1_same_sample.py --main <main.xlsx> --supplement <supplement.csv> --out outputs`
- `compare_gbs_mfs.py`: post hoc comparison of IgG pharmacokinetic parameters between GBS (AMAN or AIDP) and Miller Fisher syndrome (Supplementary Table S7 and Figure S1).
  `python compare_gbs_mfs.py --main <main.xlsx> --supplement <supplement.csv> --out outputs`

Results of multiple imputation depend on the random seed and library version; the versions used are pinned in `requirements.txt`.

## Licence

Released under the MIT Licence (see `LICENSE`). The patient data are not included in this repository; see the Data Availability Statement of the article.

## Citation

See `CITATION.cff`. Please cite the article and the archived version of this code: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24861845.svg)](https://doi.org/10.5281/zenodo.24861845) (v1.1.0). The DOI of v2.0.0 is given on its Zenodo record; the concept DOI resolves to the latest version.
