"""Post hoc comparison of IgG pharmacokinetic parameters between GBS and Miller Fisher syndrome.

Reproduces Supplementary Table S7 and Supplementary Figure S1.

Usage:
    python compare_gbs_mfs.py --main <deidentified_main.xlsx> --supplement <supplement.csv> --out outputs

GBS: patients with an AMAN or AIDP subtype (classification rules in demian/prepare.py).
MFS: classical or partial Miller Fisher syndrome at final review (column dx2).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from demian.prepare import build

PARAMS = {
    "igg_pre": "IgG day 0 (mg/dL)",
    "igg_d5": "IgG day 5, Cmax (mg/dL)",
    "igg_w2": "IgG day 14 (mg/dL)",
    "igg_w4": "IgG day 28 (mg/dL)",
    "delta1": "delta1, day 5 - day 0 (mg/dL)",
    "dIgG2w": "2-week dIgG, day 14 - day 0 (mg/dL)",
    "delta2": "delta2, day 5 - day 14 (mg/dL)",
    "t_half_bc": "Half-life, baseline-corrected (days)",
    "t_half_uncorr": "Half-life, uncorrected (days)",
}
MFS_LABELS = ["Classical MFS", "Partial MFS"]


def groups(d):
    d = d.copy()
    d["group"] = np.where(d.subtype.isin(["AMAN", "AIDP"]), "GBS",
                          np.where(d.dx2.isin(MFS_LABELS), "MFS", None))
    g = d[d.group.notna()].copy()
    g["mfs"] = (g.group == "MFS").astype(int)
    return g


def iqr(x, half_life):
    f = "{:.1f}" if half_life else "{:.0f}"
    return f"{f.format(x.median())} ({f.format(x.quantile(.25))}–{f.format(x.quantile(.75))})"


def table_s7(g):
    rows = []
    for v, lab in PARAMS.items():
        a = g.loc[g.group == "GBS", v].dropna()
        b = g.loc[g.group == "MFS", v].dropna()
        hl = v.startswith("t_half")
        rows.append(dict(var=v, label=lab, n_GBS=len(a), GBS=iqr(a, hl), n_MFS=len(b), MFS=iqr(b, hl),
                         p_MW=mannwhitneyu(a, b).pvalue))
    t = pd.DataFrame(rows)
    t["p_Holm"] = multipletests(t.p_MW, method="holm")[1]
    return t


def adjusted(g):
    out = []
    for v in ["delta1", "dIgG2w", "delta2"]:
        for name, f in [("age+weight+IgG0", f"{v} ~ mfs + age + weight_kg + igg_pre"),
                        ("+nadir GDS", f"{v} ~ mfs + age + weight_kg + igg_pre + gds_b")]:
            m = smf.ols(f, data=g).fit(cov_type="HC3")
            lo, hi = m.conf_int().loc["mfs"]
            out.append(dict(var=v, model=name, n=int(m.nobs), diff_MFS_minus_GBS=m.params["mfs"],
                            lo=lo, hi=hi, p=m.pvalues["mfs"]))
    return pd.DataFrame(out)


def covariates(g):
    out = []
    for c in ["age", "weight_kg", "mrc_b", "gds_b"]:
        a = g.loc[g.group == "GBS", c].dropna()
        b = g.loc[g.group == "MFS", c].dropna()
        out.append(dict(var=c, n_GBS=len(a), median_GBS=a.median(), n_MFS=len(b), median_MFS=b.median(),
                        p_MW=mannwhitneyu(a, b).pvalue))
    return pd.DataFrame(out)


def figure_s1(g, t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
    days, cols = [0, 5, 14, 28], ["igg_pre", "igg_d5", "igg_w2", "igg_w4"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.6, 1, 1], wspace=0.6))
    sty = {"GBS": dict(color="black", marker="o", mfc="black", ls="-"),
           "MFS": dict(color="0.45", marker="s", mfc="white", ls="--")}
    off = {"GBS": -0.4, "MFS": 0.4}
    ax = axs[0]
    for grp in ["GBS", "MFS"]:
        s = g[g.group == grp]
        med = [s[c].median() for c in cols]
        lo = [s[c].quantile(.25) for c in cols]
        hi = [s[c].quantile(.75) for c in cols]
        ax.errorbar(np.array(days) + off[grp], med, yerr=[np.subtract(med, lo), np.subtract(hi, med)],
                    capsize=2, lw=1.2, ms=4, label=f"{grp} (n = {int((g.group == grp).sum())})", **sty[grp])
    ax.set_xticks(days)
    ax.set_xlabel("Days after start of IVIG")
    ax.set_ylabel("Serum IgG (mg/dL)")
    ax.set_title("Similar IgG course in GBS and MFS", loc="left")
    ax.legend(loc="upper right")
    ax.margins(0.06)
    ti = t.set_index("var")
    for ax, (v, lab) in zip(axs[1:], [("delta1", "End-of-infusion increment\n(day 5 − day 0, mg/dL)"),
                                      ("dIgG2w", "2-week increment\n(day 14 − day 0, mg/dL)")]):
        vals = [g.loc[g.group == k, v].dropna().values for k in ["GBS", "MFS"]]
        rng = np.random.default_rng(1)
        for i, (k, y) in enumerate(zip(["GBS", "MFS"], vals)):
            ax.scatter(i + rng.uniform(-.12, .12, len(y)), y, s=9, facecolor="black" if k == "GBS" else "white",
                       edgecolor="black", lw=0.6, zorder=2)
            ax.hlines(np.median(y), i - .25, i + .25, color="black", lw=2, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"GBS\n(n = {len(vals[0])})", f"MFS\n(n = {len(vals[1])})"])
        ax.set_xlim(-.6, 1.6)
        ax.set_ylabel(lab)
        ax.margins(y=0.06)
        ax.set_title(f"P = {ti.loc[v, 'p_MW']:.2f}", loc="left")
    for a, letter in zip(axs, "abc"):
        a.text(-0.18, 1.02, letter, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = groups(build(a.main, a.supplement))
    print(g.group.value_counts().to_string())
    t = table_s7(g)
    t.to_csv(os.path.join(a.out, "table_s7_gbs_vs_mfs.csv"), index=False)
    adjusted(g).to_csv(os.path.join(a.out, "table_s7_adjusted.csv"), index=False)
    covariates(g).to_csv(os.path.join(a.out, "table_s7_covariates.csv"), index=False)
    figure_s1(g, t, os.path.join(a.out, "figure_s1_gbs_vs_mfs.png"))
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
