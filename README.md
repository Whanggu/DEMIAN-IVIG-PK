# DEMIAN: early IVIG pharmacokinetics and outcome in Guillain–Barré syndrome

Analysis code for the manuscript "Early serum immunoglobulin G pharmacokinetics after intravenous immunoglobulin as prognostic biomarkers in axonal and demyelinating Guillain–Barré syndrome: a prospective multicenter cohort study" (DEMIAN).

## Data

Participant data are **not** included in this repository. De-identified data are available from the corresponding author on reasonable request, subject to approval by the institutional review boards of the participating centres.

The code expects two de-identified input files:

| File | Content |
| --- | --- |
| main workbook (`.xlsx`, sheet `data`) | one row per patient: study code (`id`), diagnoses (`dx1`, `dx2` = final review), age, sex, weight, antecedent events, MRC sum score (`mrc_a`–`mrc_e`), GBS disability score (`gds_a`–`gds_e`), serum IgG (`igg_pre`, `igg_d5`, `igg_w2`, `igg_w4`), albumin, PKSolver output (`xls_*`) |
| supplement (`.csv`) | interim (2018) diagnosis (`C_diagnosis`), onset-to-IVIG interval in days, co-treatments |

Time points: a = admission, b = nadir, c = 4–8 weeks, d = 3 months, e = 6–12 months. "N/D" entries are treated as missing.

## Running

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
- `addendum_v1_same_sample.py` (added in v1.2.0): Table 3 of the manuscript (end-of-infusion and 2-week increments and inability to walk at 3 months in the same patients, with identical adjustment sets) and half-lives calculated only in patients with all three post-infusion samples (Table 1, Supplementary Tables S1, S4 and S7).
  `python addendum_v1_same_sample.py --main <main.xlsx> --supplement <supplement.csv> --out outputs`
- `compare_gbs_mfs.py`: post hoc comparison of IgG pharmacokinetic parameters between GBS (AMAN or AIDP) and Miller Fisher syndrome (Supplementary Table S7 and Figure S1).
  `python compare_gbs_mfs.py --main <main.xlsx> --supplement <supplement.csv> --out outputs`

Results of multiple imputation depend on the random seed and library version; the versions used are pinned in `requirements.txt`.

## Licence

Released under the MIT Licence (see `LICENSE`). The patient data are not included in this repository; see the Data Availability Statement of the article.

## Citation

See `CITATION.cff`. Please cite the article and the archived version of this code on Zenodo (v1.2.0 for the submitted manuscript; earlier versions: v1.1.0, https://doi.org/10.5281/zenodo.24861845).
