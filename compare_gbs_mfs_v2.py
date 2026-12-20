"""Post hoc comparison of IgG pharmacokinetic parameters between GBS and Miller Fisher syndrome (v2).

Reproduces Supplementary Table S7 of the revised manuscript, using the v2 data handling
(implausible day-28 IgG set to missing; half-life only from all three post-infusion samples;
nadir = worst value at admission, week 1 or week 2).

Usage:
    python compare_gbs_mfs_v2.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from analysis_v2 import prepare

PARAMS = {
    "igg_pre": "IgG day 0 (mg/dL)",
    "igg_d5": "IgG day 5 (mg/dL)",
    "igg_w2": "IgG day 14 (mg/dL)",
    "igg_w4": "IgG day 28 (mg/dL)",
    "delta1": "dIgG5, day 5 - day 0 (mg/dL)",
    "dIgG2w": "dIgG14, day 14 - day 0 (mg/dL)",
    "decline_5_14": "IgG decline 5-14, day 5 - day 14 (mg/dL)",
    "t_half_bc3": "Apparent half-life, baseline-corrected (days)",
    "t_half_raw3": "Apparent half-life, uncorrected (days)",
}


def group(d):
    g = np.where(d["subtype"].isin(["AMAN", "AIDP"]), "GBS",
                 np.where(d["dx2"].isin(["Classical MFS", "Partial MFS"]), "MFS", None))
    return d.assign(group=g)[lambda x: x["group"].notna()].copy()


def table(g):
    rows = []
    for v, lab in PARAMS.items():
        a = g.loc[g.group == "GBS", v].dropna()
        b = g.loc[g.group == "MFS", v].dropna()
        dec = 1 if "half" in lab else 0
        q = lambda x: f"{x.median():,.{dec}f} ({x.quantile(.25):,.{dec}f}-{x.quantile(.75):,.{dec}f})"
        rows.append([lab, len(a), q(a), len(b), q(b), mannwhitneyu(a, b).pvalue])
    t = pd.DataFrame(rows, columns=["Parameter", "GBS n", "GBS", "MFS n", "MFS", "P"])
    t["Holm P"] = multipletests(t["P"], method="holm")[1]
    return t


def adjusted(g):
    g = g.assign(mfs=(g.group == "MFS").astype(int))
    out = {}
    for v in ["delta1", "dIgG2w", "decline_5_14"]:
        for name, extra in [("base", ""), ("plus_nadir_gds", " + nadir_gds")]:
            f = f"{v} ~ mfs + age + weight_kg + igg_pre{extra}"
            if v == "igg_pre":
                continue
            m = smf.ols(f, data=g).fit(cov_type="HC3")
            lo, hi = m.conf_int().loc["mfs"]
            out[f"{v}_{name}"] = {"diff": m.params["mfs"], "lo": lo, "hi": hi,
                                  "p": m.pvalues["mfs"], "n": int(m.nobs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs_v2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = group(prepare(a.main, a.supplement))
    table(g).to_csv(os.path.join(a.out, "tableS7_v2.csv"), index=False)
    with open(os.path.join(a.out, "gbs_vs_mfs_adjusted_v2.json"), "w") as fh:
        json.dump(adjusted(g), fh, indent=1)


if __name__ == "__main__":
    main()
