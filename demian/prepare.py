"""Build the DEMIAN analysis dataset from the de-identified source files.

Inputs (not distributed; available on reasonable request, see README):
  - de-identified main data workbook, sheet "data"
  - de-identified supplement CSV derived from the 2018 interim data file
    (columns: id, C_diagnosis, onset_to_ivig_d, ...)

Output: a pandas DataFrame with derived exposures, outcomes and the final
subtype classification (column "subtype").
"""
import numpy as np
import pandas as pd

NUMERIC = ["age", "weight_kg", "sex_male", "inf_diarrhea", "course_vent", "death",
           "mrc_a", "mrc_b", "mrc_c", "mrc_d", "mrc_e",
           "gds_a", "gds_b", "gds_c", "gds_d", "gds_e",
           "igg_pre", "igg_d5", "igg_w2", "igg_w4", "alb_pre",
           "xls_t_half", "onset_to_ivig_d"]
CORE_FINAL2 = {"AMAN": "AMAN", "AMCBN": "AMAN", "AIDP": "AIDP"}
T_NOMINAL = np.array([0.0, 5.0, 14.0, 28.0])  # days from IVIG start


def half_life_loglinear(conc, times):
    """Elimination half-life from log-linear regression (PKSolver-style NCA).

    Uses all positive concentrations; returns NaN if fewer than two points or a
    non-negative slope.
    """
    conc = np.asarray(conc, float)
    ok = np.isfinite(conc) & (conc > 0)
    if ok.sum() < 2:
        return np.nan
    slope = np.polyfit(times[ok], np.log(conc[ok]), 1)[0]
    return np.log(2) / -slope if slope < 0 else np.nan


def classify(row):
    """Final subtype: Final(2) diagnosis, with unclassified/missing resolved by
    the 2018 interim diagnosis (see Methods)."""
    final2, interim = row["dx2"], row["interim_dx"]
    if final2 in CORE_FINAL2:
        return CORE_FINAL2[final2]
    if final2 == "Unclassified":
        if interim in ("AMAN", "AIDP"):
            return interim
        if interim in ("MFS", "PCB", "MFS/PCB"):
            return None
        return "AIDP"  # undetermined at both reviews: analysed as AIDP
    if pd.isna(final2) and interim == "AMAN":
        return "AMAN"
    return None


def build(main_xlsx, supplement_csv):
    main = pd.read_excel(main_xlsx, sheet_name="data")
    sup = pd.read_csv(supplement_csv)[["id", "C_diagnosis", "onset_to_ivig_d",
                                       "steroid", "PEtx"]]
    d = main.merge(sup, on="id", how="left")
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")  # "N/D" -> NaN
    d["interim_dx"] = d["C_diagnosis"].fillna("NA").astype(str).str.strip()
    d["subtype"] = d.apply(classify, axis=1)
    d["centre"] = d["id"].str[:2]

    d["delta1"] = d.igg_d5 - d.igg_pre
    d["delta1_100"] = d.delta1 / 100
    d["dIgG2w"] = d.igg_w2 - d.igg_pre
    d["dIgG2w_100"] = d.dIgG2w / 100
    d["delta2"] = d.igg_d5 - d.igg_w2
    d["d_mrc"] = d.mrc_d - d.mrc_b
    d["poor"] = (d.gds_d >= 3).astype(float).where(d.gds_d.notna())
    d["o2i"] = d.onset_to_ivig_d.where(d.onset_to_ivig_d.between(0, 30))

    conc = d[["igg_pre", "igg_d5", "igg_w2", "igg_w4"]].to_numpy(float)
    # Uncorrected half-life: the value exported from PKSolver (xls_t_half);
    # half_life_loglinear() on days 5/14/28 reproduces it exactly where present.
    d["t_half_uncorr"] = d["xls_t_half"]
    # Baseline-corrected half-life (IgG above pre-treatment level), recomputed
    # with the same log-linear method; uses every available post-dose point.
    d["t_half_bc"] = [half_life_loglinear(r[1:] - r[0], T_NOMINAL[1:]) for r in conc]
    return d


def primary_set(d):
    """GBS (AMAN or AIDP) with IgG before and at the end of IVIG."""
    return d[d.subtype.notna() & d.igg_pre.notna() & d.igg_d5.notna()].copy()
