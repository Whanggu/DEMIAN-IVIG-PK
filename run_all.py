"""Reproduce all DEMIAN analyses, Table 1, Table 2 and Figure 2.

Usage:
    python run_all.py --main <deidentified_main.xlsx> --supplement <supplement.csv> --out outputs
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from demian.prepare import build, primary_set
from demian.models import COVARIATES, COV_LIST, ols_hc3, coef, firth_or, mice_primary


def table1(P):
    groups = {"All": P, "AMAN": P[P.subtype == "AMAN"], "AIDP": P[P.subtype == "AIDP"]}
    rows = [("age", "Age, y"), ("sex_male", "Male sex"), ("weight_kg", "Weight, kg"),
            ("inf_diarrhea", "Antecedent diarrhoea"), ("o2i", "Onset to IVIG, d"),
            ("mrc_a", "MRCSS at admission"), ("mrc_b", "MRCSS at nadir"),
            ("mrc_d", "MRCSS at 3 months"), ("gds_b", "GDS at nadir"),
            ("gds_d", "GDS at 3 months"), ("course_vent", "Mechanical ventilation"),
            ("igg_pre", "IgG before IVIG, mg/dL"), ("igg_d5", "IgG day 5"),
            ("igg_w2", "IgG week 2"), ("igg_w4", "IgG week 4"),
            ("delta1", "delta1 (day 5 - day 0)"), ("dIgG2w", "dIgG 2 weeks (day 14 - day 0)"),
            ("delta2", "delta2 (day 5 - day 14)"), ("t_half_uncorr", "Half-life, uncorrected, d"),
            ("t_half_bc", "Half-life, baseline-corrected, d"), ("alb_pre", "Albumin before IVIG, g/dL")]
    binary = {"sex_male", "inf_diarrhea", "course_vent"}
    out = []
    for c, label in rows:
        rec = {"variable": label}
        for g, G in groups.items():
            x = G[c].dropna()
            if c in binary:
                rec[g] = f"{int(x.sum())}/{len(x)} ({100 * x.mean():.0f}%)"
            else:
                dec = 1 if c in ("alb_pre", "t_half_uncorr", "t_half_bc") else 0
                q = x.quantile([.5, .25, .75]).to_numpy()
                rec[g] = f"{q[0]:,.{dec}f} ({q[1]:,.{dec}f}-{q[2]:,.{dec}f})"
            rec["n_" + g] = len(x)
        a, b = groups["AMAN"][c].dropna(), groups["AIDP"][c].dropna()
        if c in binary:
            rec["P"] = stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
        else:
            rec["P"] = stats.mannwhitneyu(a, b).pvalue
        out.append(rec)
    return pd.DataFrame(out)


def analyses(d, P):
    R = {"n_primary": len(P), "subtypes": P.subtype.value_counts().to_dict()}
    P = P.copy()
    P["aman"] = (P.subtype == "AMAN").astype(int)
    cc = P.dropna(subset=["d_mrc"] + COV_LIST)
    f = "d_mrc ~ delta1_100 + " + COVARIATES
    R["complete_case"] = coef(ols_hc3(f, cc), "delta1_100")
    R["unadjusted"] = coef(ols_hc3("d_mrc ~ delta1_100", P.dropna(subset=["d_mrc"])), "delta1_100")
    R["interaction_aman"] = coef(ols_hc3("d_mrc ~ delta1_100*aman + " + COVARIATES, cc), "delta1_100:aman")
    for g in ("AMAN", "AIDP"):
        R["slope_" + g] = coef(ols_hc3(f, cc[cc.subtype == g]), "delta1_100")

    # delta1 vs 2-week increment in the same patients
    s2 = cc.dropna(subset=["dIgG2w"]).copy()
    for v in ("delta1", "dIgG2w"):
        s2[v + "_z"] = (s2[v] - s2[v].mean()) / s2[v].std()
    fa, fb = "d_mrc ~ delta1_z + " + COVARIATES, "d_mrc ~ dIgG2w_z + " + COVARIATES
    R["std_beta_delta1"] = coef(ols_hc3(fa, s2), "delta1_z")
    R["std_beta_dIgG2w"] = coef(ols_hc3(fb, s2), "dIgG2w_z")
    rng = np.random.default_rng(20261203)
    diffs = []
    for _ in range(2000):
        bs = s2.sample(len(s2), replace=True, random_state=rng.integers(1e9))
        diffs.append(smf.ols(fa, bs).fit().rsquared_adj - smf.ols(fb, bs).fit().rsquared_adj)
    R["adjR2"] = {"delta1": smf.ols(fa, s2).fit().rsquared_adj, "dIgG2w": smf.ols(fb, s2).fit().rsquared_adj,
                  "diff_lo": np.percentile(diffs, 2.5), "diff_hi": np.percentile(diffs, 97.5)}
    x = P[["delta1", "dIgG2w"]].dropna()
    r = stats.spearmanr(x.delta1, x.dIgG2w)
    R["rho_delta1_dIgG2w"] = {"rho": r.correlation, "p": r.pvalue, "n": len(x)}

    # Inability to walk at 3 months (Firth)
    R["firth_delta1_age_mrcb"] = firth_or(P, "delta1_100", ["age", "mrc_b"])
    R["firth_dIgG2w_age"] = firth_or(P, "dIgG2w_100", ["age"])
    R["firth_dIgG2w_age_mrcb"] = firth_or(P, "dIgG2w_100", ["age", "mrc_b"])
    R["firth_dIgG2w_age_gdsb"] = firth_or(P, "dIgG2w_100", ["age", "gds_b"])
    for o in ("gds_d", "gds_b"):
        x = P[["dIgG2w", o]].dropna()
        r = stats.spearmanr(x.dIgG2w, x[o])
        R["rho_dIgG2w_" + o] = {"rho": r.correlation, "p": r.pvalue, "n": len(x)}
    q = P.dropna(subset=["dIgG2w", "poor"]).copy()
    q["Q"] = pd.qcut(q.dIgG2w, 4, labels=False)
    R["poor_by_dIgG2w_quartile"] = q.groupby("Q").poor.agg(["sum", "count"]).astype(int).values.tolist()

    # Sensitivity analyses
    R["S_onset_to_ivig"] = coef(ols_hc3("d_mrc ~ delta1_100 + o2i + " + COVARIATES, cc.dropna(subset=["o2i"])), "delta1_100")
    R["S_no_AMCBN"] = coef(ols_hc3(f, cc[cc.dx2 != "AMCBN"]), "delta1_100")
    R["S_centre_FE"] = coef(ols_hc3("d_mrc ~ delta1_100 + C(centre) + " + COVARIATES, cc), "delta1_100")
    Pa = P.assign(d_mrc_a=P.mrc_d - P.mrc_a).dropna(subset=["d_mrc_a", "age", "mrc_a", "igg_pre", "weight_kg"])
    R["S_admission_MRCSS"] = coef(ols_hc3("d_mrc_a ~ delta1_100 + age + mrc_a + igg_pre + weight_kg", Pa), "delta1_100")
    Pe = P.assign(d_mrc_e=P.mrc_e - P.mrc_b).dropna(subset=["d_mrc_e"] + COV_LIST)
    R["S_6_12_months"] = coef(ols_hc3("d_mrc_e ~ delta1_100 + " + COVARIATES, Pe), "delta1_100")
    cook = smf.ols(f, cc).fit().get_influence().cooks_distance[0]
    R["S_cook_excluded"] = coef(ols_hc3(f, cc[cook <= 4 / len(cc)]), "delta1_100")
    mfs = d[d.dx2.isin(["Classical MFS", "Partial MFS"]) & d.igg_pre.notna() & d.igg_d5.notna()]
    R["S_incl_MFS"] = coef(ols_hc3(f, pd.concat([P, mfs]).dropna(subset=["d_mrc"] + COV_LIST)), "delta1_100")

    # Exploratory PK parameters
    R["E_delta2"] = coef(ols_hc3("d_mrc ~ I(delta2/100) + " + COVARIATES, cc.dropna(subset=["delta2"])), "I(delta2 / 100)")
    R["E_dIgG2w"] = coef(ols_hc3("d_mrc ~ dIgG2w_100 + " + COVARIATES, cc.dropna(subset=["dIgG2w"])), "dIgG2w_100")
    R["E_t_half_uncorr"] = coef(ols_hc3("d_mrc ~ t_half_uncorr + " + COVARIATES, cc.dropna(subset=["t_half_uncorr"])), "t_half_uncorr")
    R["E_t_half_bc"] = coef(ols_hc3("d_mrc ~ t_half_bc + " + COVARIATES, cc.dropna(subset=["t_half_bc"])), "t_half_bc")

    # Post hoc re-test of the 11-day baseline-corrected half-life cut-off
    for label, G in (("all", P), ("AMAN", P[P.subtype == "AMAN"])):
        h = G.dropna(subset=["t_half_bc", "poor"])
        a, b = h[h.t_half_bc > 11], h[h.t_half_bc <= 11]
        p = stats.fisher_exact([[a.poor.sum(), len(a) - a.poor.sum()], [b.poor.sum(), len(b) - b.poor.sum()]])[1]
        R["cutoff11_" + label] = {"poor_gt11": int(a.poor.sum()), "n_gt11": len(a),
                                  "poor_le11": int(b.poor.sum()), "n_le11": len(b), "fisher_p": p}
    return R


def figure2(P, path):
    col = {"AMAN": "#1f5fa8", "AIDP": "#c26a12"}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.4, 1, 1], "wspace": 0.45})
    ax, tt = axs[0], np.array([0, 5, 14, 28])
    for g, off in (("AMAN", -0.5), ("AIDP", 0.5)):
        G = P[P.subtype == g][["igg_pre", "igg_d5", "igg_w2", "igg_w4"]].to_numpy(float) / 100
        for r in G:
            ax.plot(tt, r, color=col[g], alpha=0.12, lw=0.6)
        med, q1, q3 = np.nanmedian(G, 0), np.nanpercentile(G, 25, 0), np.nanpercentile(G, 75, 0)
        ax.errorbar(tt + off, med, yerr=[med - q1, q3 - med], color=col[g], lw=1.8, marker="o", ms=3.5, capsize=2)
        ax.text(28.8, med[-1] + (1.2 if g == "AMAN" else -1.2), f"{g} (n={len(G)})", color=col[g], va="center", fontsize=7)
    ax.set_xticks(tt); ax.set_xlabel("Days from IVIG start"); ax.set_ylabel("Serum IgG (g/L)"); ax.set_xlim(-2, 40)
    B = P[P.gds_d.notna()]
    for ax, var, title in ((axs[1], "delta1", "Early increment (day 5)"), (axs[2], "dIgG2w", "2-week increment")):
        groups = [B.loc[(B.gds_d <= 2) & B[var].notna(), var] / 100, B.loc[(B.gds_d >= 3) & B[var].notna(), var] / 100]
        rng = np.random.default_rng(1)
        for i, (v, c) in enumerate(zip(groups, ["#4d4d4d", "#b2182b"])):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=9, color=c, alpha=0.7, lw=0)
            ax.hlines(np.median(v), i - 0.25, i + 0.25, color="black", lw=1.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"Walks\n(n={len(groups[0])})", f"Cannot walk\n(n={len(groups[1])})"])
        ax.set_xlim(-0.6, 1.6); ax.set_ylabel("IgG increase (g/L)"); ax.set_title(title, fontsize=8)
    for ax, letter in zip(axs, "abc"):
        ax.text(-0.18, 1.04, letter, transform=ax.transAxes, fontweight="bold")
    fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = build(a.main, a.supplement)
    P = primary_set(d)
    table1(P).to_csv(os.path.join(a.out, "table1.csv"), index=False)
    res = analyses(d, P)
    res["mice"] = {str(k): v for k, v in mice_primary(P).items()}
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    figure2(P, os.path.join(a.out, "figure2.png"))
    print(json.dumps({"n_primary": res["n_primary"], "mice_primary": res["mice"]["0"]}, default=float, indent=1))


if __name__ == "__main__":
    main()
