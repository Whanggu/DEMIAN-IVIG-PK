"""Addendum to the v1 analysis (original visit labels: b = nadir, d = 3 months).

1. Day-5 (delta1) and 2-week (dIgG2w) increments and inability to walk at 3 months
   in the same patients, with identical adjustment sets (Firth regression, Wald CIs as in v1).
2. Baseline-corrected and uncorrected half-life restricted to patients with all three
   post-infusion samples (days 5, 14 and 28): Table 1 by subtype, association with recovery
   (Supplementary Table S1), the 11-day cut-off (Supplementary Table S4) and GBS vs Miller
   Fisher syndrome (Supplementary Table S7; Holm correction across the nine parameters is in
   compare_gbs_mfs.py).

Usage:
    python addendum_v1_same_sample.py --main <main.xlsx> --supplement <supplement.csv> --out outputs
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from demian.prepare import build, primary_set, half_life_loglinear
from demian.models import COVARIATES, ols_hc3, coef, firth_or

T_POST = np.array([5.0, 14.0, 28.0])
ADJ = [("Unadjusted", []), ("Age", ["age"]),
       ("Age + admission GDS", ["age", "gds_a"]), ("Age + admission MRCSS", ["age", "mrc_a"]),
       ("Age + nadir GDS", ["age", "gds_b"]), ("Age + nadir MRCSS", ["age", "mrc_b"])]


def run(main, supplement):
    d = build(main, supplement)
    P = primary_set(d).copy()
    for c in ["mrc_a", "mrc_b", "gds_a", "gds_b"]:
        P[c] = pd.to_numeric(P[c], errors="coerce")
    R = {}
    base = P.dropna(subset=["poor", "delta1_100", "dIgG2w_100", "age"])
    rows = []
    for label, cov in ADJ:
        S = base.dropna(subset=cov)
        rows.append({"adjustment": label, "n": len(S), "events": int(S.poor.sum()),
                     "delta1": firth_or(S, "delta1_100", cov), "dIgG2w": firth_or(S, "dIgG2w_100", cov)})
    R["same_sample"] = rows

    conc = P[["igg_pre", "igg_d5", "igg_w2", "igg_w4"]].to_numpy(float)
    full3 = np.isfinite(conc).all(axis=1)
    P["t_half_bc3"] = [half_life_loglinear(r[1:] - r[0], T_POST) if ok else np.nan for r, ok in zip(conc, full3)]
    P["t_half_raw3"] = [half_life_loglinear(r[1:], T_POST) if ok else np.nan for r, ok in zip(conc, full3)]
    for v in ("t_half_bc3", "t_half_raw3"):
        x = P[v].dropna()
        R[v + "_summary"] = {"n": len(x), "median": x.median(), "q1": x.quantile(.25), "q3": x.quantile(.75)}
        cc = P.dropna(subset=["d_mrc", v] + ["age", "mrc_b", "igg_pre", "weight_kg"])
        R["E_" + v] = coef(ols_hc3(f"d_mrc ~ {v} + " + COVARIATES, cc), v)
    for label, G in (("all", P), ("AMAN", P[P.subtype == "AMAN"])):
        h = G.dropna(subset=["t_half_bc3", "poor"])
        a, b = h[h.t_half_bc3 > 11], h[h.t_half_bc3 <= 11]
        p = stats.fisher_exact([[a.poor.sum(), len(a) - a.poor.sum()], [b.poor.sum(), len(b) - b.poor.sum()]])[1]
        R["cutoff11_3pt_" + label] = {"poor_gt11": int(a.poor.sum()), "n_gt11": len(a),
                                      "poor_le11": int(b.poor.sum()), "n_le11": len(b), "fisher_p": p}
    q = lambda x: {"n": int(len(x)), "median": x.median(), "q1": x.quantile(.25), "q3": x.quantile(.75)}
    for v in ("t_half_bc3", "t_half_raw3"):
        a, b = P.loc[P.subtype == "AMAN", v].dropna(), P.loc[P.subtype == "AIDP", v].dropna()
        R["table1_" + v] = {"AMAN": q(a), "AIDP": q(b), "P": stats.mannwhitneyu(a, b).pvalue}
    # Supplementary Table S7: GBS (AMAN or AIDP) vs Miller Fisher syndrome
    conc_all = d[["igg_pre", "igg_d5", "igg_w2", "igg_w4"]].to_numpy(float)
    ok = np.isfinite(conc_all).all(axis=1)
    d = d.assign(t_half_bc3=[half_life_loglinear(r[1:] - r[0], T_POST) if o else np.nan for r, o in zip(conc_all, ok)],
                 t_half_raw3=[half_life_loglinear(r[1:], T_POST) if np.isfinite(r[1:]).all() else np.nan for r in conc_all])
    grp = np.where(d.subtype.isin(["AMAN", "AIDP"]), "GBS", np.where(d.dx2.isin(["Classical MFS", "Partial MFS"]), "MFS", None))
    for v in ("t_half_bc3", "t_half_raw3"):
        a, b = d.loc[grp == "GBS", v].dropna(), d.loc[grp == "MFS", v].dropna()
        R["S7_" + v] = {"GBS": q(a), "MFS": q(b), "P": stats.mannwhitneyu(a, b).pvalue}
    R["n_t_half_bc_any"] = int(P["t_half_bc"].notna().sum())
    R["n_t_half_bc_2pt"] = int((P["t_half_bc"].notna() & ~full3).sum())
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "addendum_v1.json"), "w") as fh:
        json.dump(run(a.main, a.supplement), fh, indent=1, default=float)


if __name__ == "__main__":
    main()
