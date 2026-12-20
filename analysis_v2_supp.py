"""Supplementary computations for the v2 analysis (Tables S1, S2, S6).

Usage: python analysis_v2_supp.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from analysis_v2 import prepare, ols, COVF, COV, mice_primary
from demian.prepare import primary_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True); ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs_v2")
    a = ap.parse_args()
    d = prepare(a.main, a.supplement)
    P = primary_set(d).copy()
    P["cmax_100"] = P.igg_d5 / 100
    R = {}
    base = P.dropna(subset=["dmrc_48"] + COV)
    for nm, x in [("delta1", "delta1_100"), ("cmax", "cmax_100"), ("d14", "dIgG2w_100"), ("decline", "decline_100"),
                  ("t_half_raw3", "t_half_raw3"), ("t_half_bc3", "t_half_bc3")]:
        R["S1_" + nm] = ols(f"dmrc_48 ~ {x} + " + COVF, base.dropna(subset=[x]), x)
    s2 = base.dropna(subset=["delta1", "dIgG2w"]).copy()
    for v in ("delta1", "dIgG2w"):
        s2[v + "_z"] = (s2[v] - s2[v].mean()) / s2[v].std()
    fa, fb = "dmrc_48 ~ delta1_z + " + COVF, "dmrc_48 ~ dIgG2w_z + " + COVF
    R["S2_std_d5"] = ols(fa, s2, "delta1_z"); R["S2_std_d14"] = ols(fb, s2, "dIgG2w_z")
    rng = np.random.default_rng(20261220); diffs = []
    for _ in range(2000):
        bs = s2.sample(len(s2), replace=True, random_state=int(rng.integers(1e9)))
        diffs.append(smf.ols(fa, bs).fit().rsquared_adj - smf.ols(fb, bs).fit().rsquared_adj)
    R["S2_adjR2"] = {"d5": smf.ols(fa, s2).fit().rsquared_adj, "d14": smf.ols(fb, s2).fit().rsquared_adj,
                     "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)), "n": len(s2)}
    seeds = []
    for s in range(1, 11):
        seeds.append(mice_primary(P, seed=20261220 + s, shifts=(0,))["0"])
    R["S6_seeds"] = {"betas": [x["beta"] for x in seeds], "his": [x["hi"] for x in seeds], "los": [x["lo"] for x in seeds]}
    with open(os.path.join(a.out, "results_v2_supp.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print(json.dumps(R, default=float)[:1500])


if __name__ == "__main__":
    main()
