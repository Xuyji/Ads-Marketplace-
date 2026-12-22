"""Real randomized ad data (Criteo Uplift v2.1). The plan is docs/criteo_protocol.md.

Nothing here touches the simulator. The only shared code is the set of estimators in causal.py.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adlab.causal import att_estimates, smd

FEATURES = [f"f{i}" for i in range(12)]
HIDDEN = [f"f{i}" for i in range(1, 12, 2)]
SEED = 20261222


def load(path: Path) -> pd.DataFrame:
    """Read the CSV once; later runs use a Parquet copy next to it."""
    copy = path.with_name("criteo.parquet")
    if not copy.exists():
        types = {**dict.fromkeys(FEATURES, "float32"),
                 **dict.fromkeys(["treatment", "conversion", "visit", "exposure"], "int8")}
        pd.read_csv(path, dtype=types).to_parquet(copy)
    return pd.read_parquet(copy)


def boosted(**kw) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=SEED, **kw)


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))


def prob(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def interval(est: float, se: float) -> dict:
    return {"estimate": float(est), "se": float(se), "ci_lo": float(est - 1.96 * se),
            "ci_hi": float(est + 1.96 * se)}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out.tolist()


# 1. Is the randomization intact?
def balance(d: pd.DataFrame, n_auc: int = 2_000_000) -> dict:
    t = d.treatment.to_numpy() == 1
    s = smd(d[FEATURES].astype("float64"), t)
    idx = np.random.default_rng(SEED).permutation(len(d))
    tr, te = idx[:n_auc], idx[n_auc:2 * n_auc]
    model = boosted().fit(d[FEATURES].iloc[tr], t[tr])
    auc = roc_auc_score(t[te], prob(model, d[FEATURES].iloc[te]))
    return {"smd": s.to_dict(), "max_abs_smd": float(s.abs().max()), "treatment_auc": float(auc),
            "intact": bool(s.abs().max() <= .05 and auc <= .52)}


# 2. What did being eligible for ads do?
def difference(y: np.ndarray, t: np.ndarray) -> dict:
    a, b = y[t], y[~t]
    est, se = a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {**interval(est, se), "rate_control": float(b.mean()), "rate_treated": float(a.mean()),
            "relative_lift": float(est / b.mean()), "p": float(2 * stats.norm.sf(abs(est / se)))}


def aipw_known_share(d: pd.DataFrame, y: np.ndarray, t: np.ndarray, make=boosted) -> dict:
    """Doubly robust ATE; the assignment share is known, so only the outcome is modelled."""
    X, p, fold = d[FEATURES], t.mean(), np.random.default_rng(SEED).integers(0, 2, len(d))
    m = np.zeros((2, len(d)))
    for k in (0, 1):
        for arm in (0, 1):
            train = (fold != k) & (t == bool(arm))
            m[arm, fold == k] = prob(make().fit(X[train], y[train]), X[fold == k])
    psi = m[1] - m[0] + t * (y - m[1]) / p - ~t * (y - m[0]) / (1 - p)
    return interval(psi.mean(), psi.std(ddof=1) / np.sqrt(len(psi)))


# 3. How wrong is comparing people who saw ads with people who didn't?
def exposure_comparison(d: pd.DataFrame, outcome: str) -> dict:
    y, t = d[outcome].to_numpy(dtype="float64"), d.treatment.to_numpy() == 1
    saw = d.exposure.to_numpy() == 1
    share = saw[t].mean()
    per_exposed = (y[t].mean() - y[~t].mean()) / share
    v1 = (y[t] - per_exposed * saw[t]).var(ddof=1) / t.sum()
    v0 = y[~t].var(ddof=1) / (~t).sum()
    return {"naive_exposed_vs_not": difference(y, saw), "exposed_share_of_treated": float(share),
            "exposed_in_control": int(saw[~t].sum()),
            "effect_per_exposed_user": interval(per_exposed, np.sqrt(v1 + v0) / share)}


# 4. Which methods undo a known bias?
def planted_bias(d: pd.DataFrame, benchmark: float, n_samples: int = 10, size: int = 400_000,
                 n_model: int = 2_000_000) -> pd.DataFrame:
    """Drop control users more often the likelier they were to visit, then try to undo it.

    Treated users are untouched, so the effect on them still equals the randomized estimate."""
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(d))
    pool, rest = idx[:n_samples * size], d.iloc[idx[n_samples * size:n_samples * size + n_model]]
    ctrl = rest[rest.treatment == 0]
    risk = boosted().fit(ctrl[FEATURES], ctrl.visit)
    rows = []
    for k in range(n_samples):
        s = d.iloc[pool[k * size:(k + 1) * size]]
        rank = pd.Series(prob(risk, s[FEATURES])).rank(pct=True).to_numpy()
        keep = (s.treatment.to_numpy() == 1) | (rng.random(size) < 1 - .9 * rank)
        s = s[keep]
        t, y = s.treatment.to_numpy() == 1, s.visit.to_numpy(dtype="float64")
        for seen, cols in (("all 12 features", FEATURES),
                           ("6 of 12 hidden", [f for f in FEATURES if f not in HIDDEN])):
            table = att_estimates(s[cols].astype("float64").reset_index(drop=True), t, y, benchmark)["table"]
            rows.append(table[["method", "estimate"]].assign(sample=k, features=seen))
    out = pd.concat(rows, ignore_index=True)
    out["method"] = out.method.replace("Naive won-vs-lost", "Naive difference")
    out["error"] = out.estimate - benchmark
    return out


def grade(errors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (seen, method), g in errors.groupby(["features", "method"], sort=False):
        half = stats.t.ppf(.975, len(g) - 1) * g.error.std(ddof=1) / np.sqrt(len(g))
        m = g.error.mean()
        rows.append({"features": seen, "method": method, "mean_estimate": g.estimate.mean(), "mean_error": m,
                     "ci_lo": m - half, "ci_hi": m + half, "recovers": bool(abs(m) <= half)})
    return pd.DataFrame(rows)


# 5. Can we target the users an ad would move?
def order_by(score: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Highest score first; ties in random order, because many users share identical features."""
    return np.lexsort((np.random.default_rng(seed).random(len(score)), -score))


def gain_terms(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Per-user terms whose average over a group is the effect of treating that group."""
    p = t.mean()
    return t * y / p - ~t * y / (1 - p)


def qini(term_sums: np.ndarray, sizes: np.ndarray) -> float:
    """Area between the cumulative gain curve and random targeting, in outcomes per user."""
    n = sizes.sum()
    gain = np.concatenate([[0], np.cumsum(term_sums)]) / n
    share = np.concatenate([[0], np.cumsum(sizes)]) / n
    return float(np.trapezoid(gain - share * gain[-1], share))


def targeting(d: pd.DataFrame, outcome: str, draws: int = 200, bins: int = 200, workers: int = 6,
              terms: np.ndarray | None = None) -> dict:
    """terms: per-user effect terms for all of d, in place of the ones that assume a constant share."""
    y, t = d[outcome].to_numpy(dtype="float64"), d.treatment.to_numpy() == 1
    idx = np.random.default_rng(SEED).permutation(len(d))
    tr, te = idx[:len(d) // 2], idx[len(d) // 2:]
    X = d[FEATURES]
    m = {arm: prob(boosted().fit(X.iloc[tr[t[tr] == arm]], y[tr[t[tr] == arm]]), X.iloc[te])
         for arm in (False, True)}
    scores = {"uplift model (T-learner)": m[True] - m[False], "predicted visit rate" if outcome == "visit"
              else f"predicted {outcome} rate": m[False]}
    terms = gain_terms(y[te], t[te]) if terms is None else terms[te]
    where = {}
    for name, score in scores.items():
        rank = np.empty(len(te), dtype="int64")
        rank[order_by(score)] = np.arange(len(te))
        where[name] = (rank * bins // len(te)).astype("int32")

    def area(w):
        return [qini(np.bincount(b, terms if w is None else terms * w, bins),
                     np.bincount(b, w, bins).astype("float64")) for b in where.values()]

    def draw(k):
        return area(np.random.default_rng([SEED, k]).poisson(1, len(te)).astype("float64"))

    with ThreadPoolExecutor(workers) as pool:
        boot = np.array(list(pool.map(draw, range(draws))))
    point = area(None)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    diff = boot[:, 0] - boot[:, 1]
    curves = {name: np.concatenate([[0], np.cumsum(np.bincount(b, terms, bins))]) / len(te)
              for name, b in where.items()}
    return {"n_scored": len(te), "effect": float(terms.mean()),
            "qini": {n: {"estimate": point[i], "ci_lo": float(lo[i]), "ci_hi": float(hi[i])}
                     for i, n in enumerate(where)},
            "gain_over_simple": {"estimate": point[0] - point[1], "ci_lo": float(np.percentile(diff, 2.5)),
                                 "ci_hi": float(np.percentile(diff, 97.5))},
            "share_of_gain": {n: {f"top {q}%": float(c[bins * q // 100] / c[-1]) for q in (10, 30, 50)}
                              for n, c in curves.items()},
            "curves": {n: c.tolist() for n, c in curves.items()}}


# 6. Added after seeing the results (see the protocol's last section).
def modelled_share(d: pd.DataFrame, outcomes: tuple[str, ...] = ("visit", "conversion")) -> dict:
    """AIPW again, with each user's assignment share modelled from the features, not taken as constant.

    psi averages to the effect on everyone, psi_treated to the effect on the treated."""
    X, t = d[FEATURES], d.treatment.to_numpy() == 1
    fold = np.random.default_rng(SEED).integers(0, 2, len(d))
    e = np.zeros(len(d))
    for k in (0, 1):
        e[fold == k] = prob(boosted().fit(X[fold != k], t[fold != k]), X[fold == k])
    out = {"share_percentiles": dict(zip(("1", "50", "99"), np.percentile(e, [1, 50, 99]).tolist()))}
    e = np.clip(e, .01, .99)
    for outcome in outcomes:
        y = d[outcome].to_numpy(dtype="float64")
        m = np.zeros((2, len(d)))
        for k in (0, 1):
            for arm in (0, 1):
                train = (fold != k) & (t == bool(arm))
                m[arm, fold == k] = prob(boosted().fit(X[train], y[train]), X[fold == k])
        psi = m[1] - m[0] + t * (y - m[1]) / e - ~t * (y - m[0]) / (1 - e)
        psi_t = (t * (y - m[0]) - ~t * e / (1 - e) * (y - m[0])) / t.mean()
        att = psi_t.mean()
        out[outcome] = {"everyone": interval(psi.mean(), psi.std(ddof=1) / np.sqrt(len(d))),
                        "treated": interval(att, (psi_t - t * att / t.mean()).std(ddof=1) / np.sqrt(len(d))),
                        "psi": psi}
    return out


def imbalance_z(d: pd.DataFrame) -> dict:
    """Difference in feature means in standard errors. Pure chance keeps these within about 3."""
    t = d.treatment.to_numpy() == 1
    return {f: float(stats.ttest_ind(d[f].to_numpy("float64")[t], d[f].to_numpy("float64")[~t],
                                     equal_var=False).statistic) for f in FEATURES}
