"""DEMIAN revised analysis (v2, December 2026).

Changes from v1, after review of the case report form (RIdIN-GBS, Form B schedule):
  - Clinical visits a-e are admission, week 1, week 2, weeks 4-8 and weeks 12-24
    (v1 labelled b as "nadir", d as "3 months" and e as "6-12 months").
  - Nadir = worst value recorded at admission, week 1 or week 2
    (lowest MRCSS, highest GDS).
  - Primary outcome: change in MRCSS from nadir to weeks 4-8.
  - Primary severity covariate: admission MRCSS (known at day 5);
    nadir severity is a sensitivity analysis.
  - Walking outcome: GDS >= 3 at weeks 4-8.
  - Half-life only from all three post-infusion samples (days 5, 14, 28).
  - Day-5 and day-14 increments compared in the same patients with the same covariates.

Usage:
    python analysis_v2.py --main <main.xlsx> --supplement <supplement.csv> --out outputs_v2
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import optimize, stats
from statsmodels.imputation.mice import MICEData

from demian.prepare import build, primary_set, half_life_loglinear

COV = ["age", "mrc_a", "igg_pre", "weight_kg"]
COVF = " + ".join(COV)
SEED = 20261220
T_POST = np.array([5.0, 14.0, 28.0])


# ----------------------------------------------------------------- data
def prepare(main, supplement):
    d = build(main, supplement).copy()
    for c in [f"{p}_{v}" for p in ("mrc", "gds") for v in "abcde"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["nadir_mrc"] = d[["mrc_a", "mrc_b", "mrc_c"]].min(axis=1)
    d["nadir_gds"] = d[["gds_a", "gds_b", "gds_c"]].max(axis=1)
    d["dmrc_48"] = d["mrc_d"] - d["nadir_mrc"]            # primary outcome
    d["dmrc_1224"] = d["mrc_e"] - d["nadir_mrc"]
    d["poor"] = (d["gds_d"] >= 3).astype(float).where(d["gds_d"].notna())
    d["poor_1224"] = (d["gds_e"] >= 3).astype(float).where(d["gds_e"].notna())
    # implausible day-28 IgG (below 50% of the pre-treatment level) set to missing
    bad = d["igg_w4"] < 0.5 * d["igg_pre"]
    d["igg_w4_flag"] = bad.astype(int)
    d.loc[bad, "igg_w4"] = np.nan
    d["decline_5_14"] = d["igg_d5"] - d["igg_w2"]
    d["decline_100"] = d["decline_5_14"] / 100
    conc = d[["igg_pre", "igg_d5", "igg_w2", "igg_w4"]].to_numpy(float)
    full3 = np.isfinite(conc[:, 1:]).all(axis=1)
    d["t_half_bc3"] = [half_life_loglinear(r[1:] - r[0], T_POST) if ok and np.isfinite(r[0]) else np.nan
                       for r, ok in zip(conc, full3)]
    d["t_half_raw3"] = [half_life_loglinear(r[1:], T_POST) if ok else np.nan for r, ok in zip(conc, full3)]
    d["dalb_14"] = d["alb_w2"] - d["alb_pre"]
    d["extra_tx"] = (d["steroid"].eq("Yes") | d["PEtx"].eq("Yes")).astype(int)
    return d


# ----------------------------------------------------------------- models
def ols(formula, data, term):
    r = smf.ols(formula, data=data).fit(cov_type="HC3")
    lo, hi = r.conf_int().loc[term]
    return {"beta": r.params[term], "lo": lo, "hi": hi, "p": r.pvalues[term], "n": int(r.nobs)}


def _firth_fit(y, X, fixed=None, maxit=300, tol=1e-9):
    """Firth logistic fit; optional fixed = (index, value) for profiling."""
    k = X.shape[1]
    free = np.ones(k, bool)
    b = np.zeros(k)
    if fixed is not None:
        free[fixed[0]] = False
        b[fixed[0]] = fixed[1]
    for _ in range(maxit):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        I = X.T @ (X * w[:, None])
        Iinv = np.linalg.pinv(I)
        xw = X * np.sqrt(w)[:, None]
        h = np.einsum("ij,jk,ik->i", xw, Iinv, xw)
        U = X.T @ (y - p + h * (0.5 - p))
        step = np.zeros(k)
        step[free] = np.linalg.pinv(I[np.ix_(free, free)]) @ U[free]
        m = np.max(np.abs(step))
        if m > 5:
            step *= 5 / m
        b += step
        if m < tol:
            break
    eta = np.clip(X @ b, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    w = p * (1 - p)
    I = X.T @ (X * w[:, None])
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(I)[1]
    return b, ll, np.sqrt(np.diag(np.linalg.pinv(I)))


def firth(data, outcome, exposure, covariates):
    dd = data.dropna(subset=[outcome, exposure] + covariates)
    y = dd[outcome].to_numpy(float)
    X = np.column_stack([np.ones(len(dd)), dd[exposure]] + [dd[c] for c in covariates]).astype(float)
    b, ll, se = _firth_fit(y, X)
    # penalised profile-likelihood interval (Heinze & Schemper)
    crit = stats.chi2.ppf(0.95, 1) / 2

    def g(v):
        return ll - _firth_fit(y, X, fixed=(1, v))[1] - crit

    lo = optimize.brentq(g, b[1] - 10 * se[1], b[1])
    hi = optimize.brentq(g, b[1], b[1] + 10 * se[1])
    lr = 2 * (ll - _firth_fit(y, X, fixed=(1, 0.0))[1])
    return {"OR": float(np.exp(b[1])), "lo": float(np.exp(lo)), "hi": float(np.exp(hi)),
            "p": float(stats.chi2.sf(lr, 1)), "wald_lo": float(np.exp(b[1] - 1.96 * se[1])),
            "wald_hi": float(np.exp(b[1] + 1.96 * se[1])), "n": len(dd), "events": int(y.sum())}


def rubin(est):
    q = np.array([a for a, _ in est]); u = np.array([b for _, b in est]); M = len(q)
    qbar, W, B = q.mean(), u.mean(), q.var(ddof=1)
    T = W + (1 + 1 / M) * B
    r = (1 + 1 / M) * B / W
    df = (M - 1) * (1 + 1 / r) ** 2
    t = stats.t.ppf(0.975, df)
    return {"beta": qbar, "lo": qbar - t * np.sqrt(T), "hi": qbar + t * np.sqrt(T),
            "p": 2 * stats.t.sf(abs(qbar / np.sqrt(T)), df)}


def mice_primary(P, m=50, burn_in=10, between=2, seed=SEED, shifts=(0, -10, -5, 5, 10)):
    P = P.copy()
    P["aman"] = (P.subtype == "AMAN").astype(float)
    cols = ["mrc_d", "nadir_mrc", "mrc_a", "age", "weight_kg", "igg_pre", "delta1_100",
            "nadir_gds", "gds_a", "gds_d", "aman"]
    D = P[cols].astype(float).reset_index(drop=True)
    miss = D["mrc_d"].isna().to_numpy()
    imp = MICEData(D, rng=seed)
    imp.update_all(burn_in)
    fits = {s: [] for s in shifts}
    for _ in range(m):
        imp.update_all(between)
        X = imp.data.copy()
        X["nadir_mrc"] = X["nadir_mrc"].clip(0, 80)
        for s in shifts:
            Y = X.copy()
            Y.loc[miss, "mrc_d"] = (Y.loc[miss, "mrc_d"] + s).clip(0, 80)
            Y["dmrc_48"] = Y["mrc_d"] - Y["nadir_mrc"]
            r = smf.ols("dmrc_48 ~ delta1_100 + " + COVF, Y).fit(cov_type="HC3")
            fits[s].append((r.params["delta1_100"], r.bse["delta1_100"] ** 2))
    return {str(s): {**rubin(v), "n": len(P)} for s, v in fits.items()}


def smd(a, b, binary=False):
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    if binary:
        p1, p2 = a.mean(), b.mean()
        s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
        return (p1 - p2) / s if s > 0 else np.nan
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else np.nan


def describe(x, binary, dec=0):
    x = x.dropna()
    if len(x) == 0:
        return "–"
    if binary:
        return f"{int(x.sum())}/{len(x)} ({100 * x.mean():.0f}%)"
    q = x.quantile([.5, .25, .75])
    return f"{q.iloc[0]:,.{dec}f} ({q.iloc[1]:,.{dec}f}–{q.iloc[2]:,.{dec}f})"


# ----------------------------------------------------------------- tables
T1_ROWS = [("age", "Age, y", 0), ("sex_male", "Male sex", None), ("weight_kg", "Weight, kg", 0),
           ("inf_diarrhea", "Antecedent diarrhea", None), ("o2i", "Onset to IVIG, d", 0),
           ("mrc_a", "MRCSS at admission", 0), ("nadir_mrc", "MRCSS at nadir (admission to week 2)", 0),
           ("mrc_d", "MRCSS at weeks 4–8", 0), ("mrc_e", "MRCSS at weeks 12–24", 0),
           ("gds_a", "GDS at admission", 0), ("nadir_gds", "GDS at nadir (admission to week 2)", 0),
           ("gds_d", "GDS at weeks 4–8", 0), ("course_vent", "Mechanical ventilation", None),
           ("extra_tx", "Corticosteroids or plasma exchange", None),
           ("igg_pre", "IgG day 0, mg/dL", 0), ("igg_d5", "IgG day 5", 0), ("igg_w2", "IgG day 14", 0),
           ("igg_w4", "IgG day 28", 0), ("delta1", "ΔIgG5 (day 5 − day 0)", 0),
           ("dIgG2w", "ΔIgG14 (day 14 − day 0)", 0), ("decline_5_14", "IgG decline5–14 (day 5 − day 14)", 0),
           ("t_half_bc3", "Apparent half-life, baseline-corrected, d", 1),
           ("alb_pre", "Albumin day 0, g/dL", 1)]


def table1(P):
    G = {"All": P, "AMAN": P[P.subtype == "AMAN"], "AIDP": P[P.subtype == "AIDP"]}
    out = []
    for c, lab, dec in T1_ROWS:
        binary = dec is None
        rec = {"Variable": lab}
        for g, S in G.items():
            rec[g] = describe(S[c], binary, dec or 0)
            rec["n_" + g] = int(S[c].notna().sum())
        a, b = G["AMAN"][c].dropna(), G["AIDP"][c].dropna()
        if binary:
            rec["P"] = stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
        else:
            rec["P"] = stats.mannwhitneyu(a, b).pvalue
        out.append(rec)
    return pd.DataFrame(out)


def missing_table(A, B, la, lb):
    rows = [("age", "Age, y", 0), ("sex_male", "Male sex", None), ("aman", "AMAN subtype", None),
            ("weight_kg", "Weight, kg", 0), ("o2i", "Onset to IVIG, d", 0), ("mrc_a", "MRCSS at admission", 0),
            ("gds_a", "GDS at admission", 0), ("nadir_gds", "GDS at nadir", 0), ("igg_pre", "IgG day 0, mg/dL", 0),
            ("course_vent", "Mechanical ventilation", None)]
    out = []
    for c, lab, dec in rows:
        binary = dec is None
        out.append({"Variable": lab, la: describe(A[c], binary, dec or 0), lb: describe(B[c], binary, dec or 0),
                    "SMD": smd(A[c], B[c], binary)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------- analyses
def analyses(d, P, G93):
    R = {"n_primary": len(P), "subtypes": P.subtype.value_counts().to_dict()}
    P = P.copy()
    P["aman"] = (P.subtype == "AMAN").astype(int)
    R["n_outcome"] = int(P.dmrc_48.notna().sum())
    R["n_walk"] = int(P.poor.notna().sum())
    R["poor_events"] = int(P.poor.sum())
    R["day28_implausible"] = int(d.igg_w4_flag.sum())
    R["deaths_primary"] = int(P.death.sum())
    R["deaths_with_week48_outcome"] = int(P.loc[P.death == 1, "mrc_d"].notna().sum())
    f = "dmrc_48 ~ delta1_100 + " + COVF
    cc = P.dropna(subset=["dmrc_48", "delta1_100"] + COV)
    R["complete_case"] = ols(f, cc, "delta1_100")
    R["unadjusted"] = ols("dmrc_48 ~ delta1_100", P.dropna(subset=["dmrc_48"]), "delta1_100")
    R["interaction_aman"] = ols("dmrc_48 ~ delta1_100*aman + " + COVF, cc, "delta1_100:aman")
    for g in ("AMAN", "AIDP"):
        R["slope_" + g] = ols(f, cc[cc.subtype == g], "delta1_100")
    iqr = P.delta1.quantile(.75) - P.delta1.quantile(.25)
    R["delta1_iqr"] = iqr

    # sensitivity
    S = {}
    S["nadir_MRCSS_covariate"] = ols("dmrc_48 ~ delta1_100 + age + nadir_mrc + igg_pre + weight_kg",
                                     P.dropna(subset=["dmrc_48", "nadir_mrc"]), "delta1_100")
    S["MRCSS_wk48_adj_admission"] = ols("mrc_d ~ delta1_100 + " + COVF, P.dropna(subset=["mrc_d"] + COV), "delta1_100")
    S["outcome_wk1224"] = ols("dmrc_1224 ~ delta1_100 + " + COVF, P.dropna(subset=["dmrc_1224"] + COV), "delta1_100")
    S["onset_to_ivig"] = ols("dmrc_48 ~ delta1_100 + o2i + " + COVF, cc.dropna(subset=["o2i"]), "delta1_100")
    S["no_AMCBN"] = ols(f, cc[cc.dx2 != "AMCBN"], "delta1_100")
    S["centre_FE"] = ols("dmrc_48 ~ delta1_100 + C(centre) + " + COVF, cc, "delta1_100")
    cook = smf.ols(f, cc).fit().get_influence().cooks_distance[0]
    S["cook_excluded"] = ols(f, cc[cook <= 4 / len(cc)], "delta1_100")
    S["no_extra_treatment"] = ols(f, cc[cc.extra_tx == 0], "delta1_100")
    confirmed = cc[cc.dx2.isin(["AMAN", "AMCBN", "AIDP"])]
    S["confirmed_subtype_only"] = ols(f, confirmed, "delta1_100")
    mfs = d[d.dx2.isin(["Classical MFS", "Partial MFS"]) & d.igg_pre.notna() & d.igg_d5.notna()]
    S["incl_MFS"] = ols(f, pd.concat([cc, mfs]).dropna(subset=["dmrc_48", "delta1_100"] + COV), "delta1_100")
    R["sensitivity"] = S
    R["n_confirmed_subtype"] = int(len(confirmed))

    # walking: day-5 vs day-14 in the same patients, same covariates
    both = P.dropna(subset=["poor", "delta1_100", "dIgG2w_100"])
    adj = [("Unadjusted", []), ("Age", ["age"]), ("Age + admission GDS", ["age", "gds_a"]),
           ("Age + admission MRCSS", ["age", "mrc_a"]), ("Age + nadir GDS", ["age", "nadir_gds"]),
           ("Age + nadir MRCSS", ["age", "nadir_mrc"])]
    tab = []
    for lab, cv in adj:
        sub = both.dropna(subset=cv) if cv else both
        tab.append({"Adjustment": lab, "n": len(sub), "events": int(sub.poor.sum()),
                    "ΔIgG5": firth(sub, "poor", "delta1_100", cv), "ΔIgG14": firth(sub, "poor", "dIgG2w_100", cv)})
    R["walk_same_sample"] = tab
    R["walk_all_available"] = {
        "d5_age": firth(P, "poor", "delta1_100", ["age"]),
        "d5_age_admGDS": firth(P, "poor", "delta1_100", ["age", "gds_a"]),
        "d14_age": firth(P, "poor", "dIgG2w_100", ["age"]),
        "d14_age_admGDS": firth(P, "poor", "dIgG2w_100", ["age", "gds_a"]),
        "d14_age_nadirGDS": firth(P, "poor", "dIgG2w_100", ["age", "nadir_gds"]),
        "d14_age_1224": firth(P, "poor_1224", "dIgG2w_100", ["age"]),
        "d5_age_1224": firth(P, "poor_1224", "delta1_100", ["age"]),
    }
    # added explanatory value of each increment over a clinical model (same sample)
    base = ["age", "gds_a"]
    bb = both.dropna(subset=base)
    import statsmodels.api as sm
    def auc(cols):
        X = sm.add_constant(bb[cols].astype(float)); m = sm.Logit(bb.poor, X).fit(disp=0)
        from sklearn.metrics import roc_auc_score
        return roc_auc_score(bb.poor, m.predict(X))
    try:
        R["auc_same_sample"] = {"n": len(bb), "clinical": auc(base), "plus_d5": auc(base + ["delta1_100"]),
                                "plus_d14": auc(base + ["dIgG2w_100"])}
    except Exception as e:  # sklearn missing
        R["auc_same_sample"] = {"error": str(e)}

    # correlations
    def rho(a, b, data=P):
        x = data[[a, b]].dropna(); r = stats.spearmanr(x[a], x[b])
        return {"rho": r.correlation, "p": r.pvalue, "n": len(x)}
    R["rho"] = {"d5_d14": rho("delta1", "dIgG2w"), "d14_admGDS": rho("dIgG2w", "gds_a"),
                "d14_nadirGDS": rho("dIgG2w", "nadir_gds"), "d14_admMRC": rho("dIgG2w", "mrc_a"),
                "d5_admGDS": rho("delta1", "gds_a"), "d5_nadirGDS": rho("delta1", "nadir_gds"),
                "decline_admGDS": rho("decline_5_14", "gds_a"), "decline_nadirGDS": rho("decline_5_14", "nadir_gds"),
                "d14_albpre": rho("dIgG2w", "alb_pre"), "d14_alb14": rho("dIgG2w", "alb_w2"),
                "d14_dalb": rho("dIgG2w", "dalb_14"), "decline_dalb": rho("decline_5_14", "dalb_14"),
                "albpre_nadirGDS": rho("alb_pre", "nadir_gds")}
    R["n_alb"] = {c: int(P[c].notna().sum()) for c in ["alb_pre", "alb_w1", "alb_w2", "alb_w4"]}
    R["decline_walk_age"] = firth(P, "poor", "decline_100", ["age"])
    R["decline_walk_age_admGDS"] = firth(P, "poor", "decline_100", ["age", "gds_a"])

    # half-life (three samples only) and re-test of 11-day cut-off
    R["t_half_n"] = {"bc3": int(P.t_half_bc3.notna().sum()), "raw3": int(P.t_half_raw3.notna().sum())}
    R["E_t_half_bc3"] = ols("dmrc_48 ~ t_half_bc3 + " + COVF, P.dropna(subset=["dmrc_48", "t_half_bc3"] + COV), "t_half_bc3")
    for lab, Gx in (("all", P), ("AMAN", P[P.subtype == "AMAN"])):
        h = Gx.dropna(subset=["t_half_bc3", "poor"])
        a, b = h[h.t_half_bc3 > 11], h[h.t_half_bc3 <= 11]
        R["cutoff11_" + lab] = {"poor_gt11": int(a.poor.sum()), "n_gt11": len(a), "poor_le11": int(b.poor.sum()),
                                "n_le11": len(b),
                                "p": stats.fisher_exact([[a.poor.sum(), len(a) - a.poor.sum()],
                                                         [b.poor.sum(), len(b) - b.poor.sum()]])[1]}
    R["E_d14"] = ols("dmrc_48 ~ dIgG2w_100 + " + COVF, P.dropna(subset=["dmrc_48", "dIgG2w_100"] + COV), "dIgG2w_100")
    R["E_decline"] = ols("dmrc_48 ~ decline_100 + " + COVF, P.dropna(subset=["dmrc_48", "decline_100"] + COV), "decline_100")

    # quartiles of the 2-week increment
    q = P.dropna(subset=["dIgG2w", "poor"]).copy()
    q["Q"] = pd.qcut(q.dIgG2w, 4, labels=False)
    R["poor_by_d14_quartile"] = q.groupby("Q").poor.agg(["sum", "count"]).astype(int).values.tolist()
    return R


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs_v2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = prepare(a.main, a.supplement)
    d["aman"] = (d.subtype == "AMAN").astype(float)
    G93 = d[d.subtype.isin(["AMAN", "AIDP"])].copy()
    P = primary_set(d).copy()
    P["aman"] = (P.subtype == "AMAN").astype(float)
    table1(P).to_csv(os.path.join(a.out, "table1_v2.csv"), index=False)
    inP = G93.index.isin(P.index)
    missing_table(G93[inP], G93[~inP], "Included (n=%d)" % inP.sum(), "Excluded (n=%d)" % (~inP).sum()) \
        .to_csv(os.path.join(a.out, "tableS8_ig_missing.csv"), index=False)
    obs = P.dmrc_48.notna()
    missing_table(P[obs], P[~obs], "Outcome observed (n=%d)" % obs.sum(), "Outcome missing (n=%d)" % (~obs).sum()) \
        .to_csv(os.path.join(a.out, "tableS9_outcome_missing.csv"), index=False)
    R = analyses(d, P, G93)
    R["mice"] = mice_primary(P)
    with open(os.path.join(a.out, "results_v2.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print(json.dumps({"n": R["n_primary"], "mice": R["mice"]["0"], "cc": R["complete_case"]}, default=float, indent=1))


if __name__ == "__main__":
    main()
