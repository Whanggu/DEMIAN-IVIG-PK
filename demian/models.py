"""Statistical models used in the DEMIAN analysis."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.imputation.mice import MICEData

COVARIATES = "age + mrc_b + igg_pre + weight_kg"
COV_LIST = ["age", "mrc_b", "igg_pre", "weight_kg"]


def ols_hc3(formula, data):
    return smf.ols(formula, data=data).fit(cov_type="HC3")


def coef(res, term):
    lo, hi = res.conf_int().loc[term]
    return {"beta": res.params[term], "lo": lo, "hi": hi,
            "p": res.pvalues[term], "n": int(res.nobs)}


def firth_logistic(y, X, maxit=200, tol=1e-8):
    """Firth-penalised logistic regression (Jeffreys prior); Wald CIs."""
    b = np.zeros(X.shape[1])
    for _ in range(maxit):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        info_inv = np.linalg.inv(X.T @ (X * w[:, None]))
        xw = X * np.sqrt(w)[:, None]
        h = np.einsum("ij,jk,ik->i", xw, info_inv, xw)
        step = info_inv @ (X.T @ (y - p + h * (0.5 - p)))
        b += step
        if np.max(np.abs(step)) < tol:
            break
    return b, np.sqrt(np.diag(info_inv))


def firth_or(data, exposure, covariates):
    dd = data.dropna(subset=["poor", exposure] + covariates)
    X = np.column_stack([np.ones(len(dd)), dd[exposure]] + [dd[c] for c in covariates])
    b, se = firth_logistic(dd["poor"].to_numpy(float), X)
    z = b[1] / se[1]
    return {"OR": np.exp(b[1]), "lo": np.exp(b[1] - 1.96 * se[1]),
            "hi": np.exp(b[1] + 1.96 * se[1]), "p": 2 * stats.norm.sf(abs(z)),
            "n": len(dd), "events": int(dd["poor"].sum())}


def mice_primary(P, m=50, burn_in=10, between=2, seed=20261203, shifts=(0, -5, -10)):
    """Primary model with MICE (predictive mean matching, statsmodels MICEData),
    Rubin's rules, and delta-adjusted MNAR sensitivity on imputed 3-month MRCSS."""
    P = P.copy()
    P["aman"] = (P["subtype"] == "AMAN").astype(float)
    cols = ["mrc_d", "mrc_b", "mrc_a", "age", "weight_kg", "igg_pre",
            "delta1_100", "gds_b", "gds_d", "aman"]
    D = P[cols].astype(float).reset_index(drop=True)
    miss = D["mrc_d"].isna().to_numpy()
    # statsmodels >= 0.15 draws from its own Generator: the seed must be passed
    # as rng= (np.random.seed has no effect on MICEData).
    imp = MICEData(D, rng=seed)
    imp.update_all(burn_in)
    fits = {s: [] for s in shifts}
    for _ in range(m):
        imp.update_all(between)
        X = imp.data.copy()
        for s in shifts:
            Y = X.copy()
            Y.loc[miss, "mrc_d"] += s
            Y["d_mrc"] = Y["mrc_d"] - Y["mrc_b"]
            r = ols_hc3("d_mrc ~ delta1_100 + " + COVARIATES, Y)
            fits[s].append((r.params["delta1_100"], r.bse["delta1_100"] ** 2))
    out = {}
    for s, v in fits.items():
        q = np.array([a for a, _ in v]); u = np.array([b for _, b in v]); M = len(q)
        qbar, W, B = q.mean(), u.mean(), q.var(ddof=1)
        T = W + (1 + 1 / M) * B
        r_ = (1 + 1 / M) * B / W
        df = (M - 1) * (1 + 1 / r_) ** 2
        t = stats.t.ppf(0.975, df)
        out[s] = {"beta": qbar, "lo": qbar - t * np.sqrt(T), "hi": qbar + t * np.sqrt(T),
                  "p": 2 * stats.t.sf(abs(qbar / np.sqrt(T)), df), "n": len(P)}
    return out
