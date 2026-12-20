"""Sensitivity analysis (v2 definitions): multiple imputation of missing serum IgG values.

All GBS patients (AMAN or AIDP, n = 93) are included. Missing IgG values at
days 0, 5, 14 and 28 are imputed together with covariates and outcomes by
chained equations (predictive mean matching). In each completed dataset the
PK parameters are derived from the imputed IgG profile, the models are fitted,
and estimates are pooled with Rubin's rules.

Usage:
    python sensitivity_impute_igg.py --main <main.xlsx> --supplement <supplement.csv> --out outputs
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.imputation.mice import MICEData

from demian.prepare import half_life_loglinear, T_NOMINAL
from analysis_v2 import prepare
from demian.models import firth_logistic

IMPUTE_COLS = ["igg_pre", "igg_d5", "igg_w2", "igg_w4", "weight_kg", "age", "sex_male",
               "aman", "mrc_a", "nadir_mrc", "mrc_d", "gds_a", "nadir_gds", "gds_d"]
COVARIATES = "age + mrc_a + igg_pre + weight_kg"


def derive(X):
    X = X.copy()
    X["delta1_100"] = (X.igg_d5 - X.igg_pre) / 100
    X["dIgG2w_100"] = (X.igg_w2 - X.igg_pre) / 100
    X["delta2_100"] = (X.igg_d5 - X.igg_w2) / 100
    X["cmax_100"] = X.igg_d5 / 100
    X["d_mrc"] = X.mrc_d - X.nadir_mrc
    X["poor"] = (X.gds_d >= 3).astype(float)
    conc = X[["igg_pre", "igg_d5", "igg_w2", "igg_w4"]].to_numpy(float)
    X["t_half_uncorr"] = [half_life_loglinear(r[1:], T_NOMINAL[1:]) for r in conc]
    X["t_half_bc"] = [half_life_loglinear(r[1:] - r[0], T_NOMINAL[1:]) for r in conc]
    return X


def ols_term(formula, data, term):
    r = smf.ols(formula, data=data).fit(cov_type="HC3")
    return r.params[term], r.bse[term] ** 2, int(r.nobs)


def firth_damped(y, X, maxit=500, tol=1e-8, max_step=1.0):
    """Firth logistic regression with step-length control (same estimator as
    demian.models.firth_logistic, made robust for imputed datasets)."""
    b = np.zeros(X.shape[1])
    for _ in range(maxit):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        info_inv = np.linalg.pinv(X.T @ (X * w[:, None]))
        xw = X * np.sqrt(w)[:, None]
        h = np.einsum("ij,jk,ik->i", xw, info_inv, xw)
        step = info_inv @ (X.T @ (y - p + h * (0.5 - p)))
        big = np.max(np.abs(step))
        if big > max_step:
            step *= max_step / big
        b += step
        if big < tol:
            break
    return b, np.sqrt(np.diag(info_inv))


def firth_term(data, exposure, covs):
    dd = data.dropna(subset=[exposure] + covs)
    X = np.column_stack([np.ones(len(dd)), dd[exposure]] + [dd[c] for c in covs])
    b, se = firth_damped(dd["poor"].to_numpy(float), X)
    return b[1], se[1] ** 2, len(dd)


def rubin(est, log_scale=False):
    q = np.array([e[0] for e in est]); u = np.array([e[1] for e in est]); M = len(q)
    qbar, W, B = q.mean(), u.mean(), q.var(ddof=1)
    T = W + (1 + 1 / M) * B
    df = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2 if B > 0 else np.inf
    t = stats.t.ppf(0.975, df)
    lo, hi = qbar - t * np.sqrt(T), qbar + t * np.sqrt(T)
    p = 2 * stats.t.sf(abs(qbar / np.sqrt(T)), df)
    n = int(np.median([e[2] for e in est]))
    if log_scale:
        return {"OR": np.exp(qbar), "lo": np.exp(lo), "hi": np.exp(hi), "p": p, "n": n, "M": M}
    return {"beta": qbar, "lo": lo, "hi": hi, "p": p, "n": n, "M": M}


def run(d, m=50, seed=20261220):
    G = d[d.subtype.notna()].copy()
    G["aman"] = (G.subtype == "AMAN").astype(float)
    D = G[IMPUTE_COLS].astype(float).reset_index(drop=True)
    imp = MICEData(D, rng=seed)
    imp.update_all(10)
    models = {
        "dMRCSS ~ delta1": lambda X: ols_term("d_mrc ~ delta1_100 + " + COVARIATES, X, "delta1_100"),
        "dMRCSS ~ delta1 x subtype (AMAN)": lambda X: ols_term("d_mrc ~ delta1_100*aman + " + COVARIATES, X, "delta1_100:aman"),
        "dMRCSS ~ delta1, AMAN only": lambda X: ols_term("d_mrc ~ delta1_100 + " + COVARIATES, X[X.aman == 1], "delta1_100"),
        "dMRCSS ~ delta1, AIDP only": lambda X: ols_term("d_mrc ~ delta1_100 + " + COVARIATES, X[X.aman == 0], "delta1_100"),
        "dMRCSS ~ dIgG2w": lambda X: ols_term("d_mrc ~ dIgG2w_100 + " + COVARIATES, X, "dIgG2w_100"),
        "dMRCSS ~ delta2": lambda X: ols_term("d_mrc ~ delta2_100 + " + COVARIATES, X, "delta2_100"),
        "dMRCSS ~ Cmax": lambda X: ols_term("d_mrc ~ cmax_100 + " + COVARIATES, X, "cmax_100"),
        "dMRCSS ~ t_half_uncorr": lambda X: ols_term("d_mrc ~ t_half_uncorr + " + COVARIATES, X.dropna(subset=["t_half_uncorr"]), "t_half_uncorr"),
        "dMRCSS ~ t_half_bc (log)": lambda X: ols_term("d_mrc ~ np.log(t_half_bc) + " + COVARIATES, X.dropna(subset=["t_half_bc"]), "np.log(t_half_bc)"),
    }
    logit = {
        "poor ~ delta1 (age)": ("delta1_100", ["age"]),
        "poor ~ delta1 (age, admission GDS)": ("delta1_100", ["age", "gds_a"]),
        "poor ~ dIgG2w (age)": ("dIgG2w_100", ["age"]),
        "poor ~ dIgG2w (age, admission GDS)": ("dIgG2w_100", ["age", "gds_a"]),
        "poor ~ dIgG2w (age, nadir GDS)": ("dIgG2w_100", ["age", "nadir_gds"]),
        "poor ~ t_half_uncorr (age)": ("t_half_uncorr", ["age"]),
    }
    est = {k: [] for k in list(models) + list(logit)}
    pk_summ = []
    for _ in range(m):
        imp.update_all(2)
        X = derive(imp.data)
        pk_summ.append(X[["delta1_100", "dIgG2w_100", "t_half_uncorr", "t_half_bc"]].median())
        for k, f in models.items():
            est[k].append(f(X))
        for k, (e, c) in logit.items():
            est[k].append(firth_term(X, e, c))
    out = {k: rubin(v, log_scale=k.startswith("poor")) for k, v in est.items()}
    out["_n_patients"] = len(G)
    out["_median_imputed_PK"] = pd.concat(pk_summ, axis=1).mean(axis=1).to_dict()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--supplement", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--m", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = run(prepare(a.main, a.supplement), m=a.m)
    with open(os.path.join(a.out, "sensitivity_impute_igg_v2.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
