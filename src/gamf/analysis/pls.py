"""Compact PLS-SEM (PLS path modelling) used as the Python fallback for O3.

Algorithm (Lohmoeller 1989; Hair et al. 2022): standardized indicators, Mode A outer estimation, path
weighting inner scheme, iterate until weights change < 1e-7, path coefficients by OLS on construct scores.
Weights are rescaled so that training scores have unit variance; the fitted model can score new data with
the training standardization (needed for out-of-sample Q2_predict).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PLSFit:
    blocks: dict[str, list[str]]
    paths: list[tuple[str, str]]
    means: pd.Series
    sds: pd.Series
    weights: dict[str, np.ndarray]
    loadings: dict[str, np.ndarray]
    scores: pd.DataFrame
    coefs: dict[tuple[str, str], float]
    r2: dict[str, float]
    iterations: int
    converged: bool

    def score(self, data: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for lv, cols in self.blocks.items():
            Xs = (data[cols] - self.means[cols]) / self.sds[cols]
            out[lv] = Xs.to_numpy(float) @ self.weights[lv]
        return pd.DataFrame(out, index=data.index)

    def predecessors(self, lv: str) -> list[str]:
        return [a for a, b in self.paths if b == lv]


def _std(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / v.std(ddof=1)


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_pls(data: pd.DataFrame, blocks: dict[str, list[str]], paths: list[tuple[str, str]],
            max_iter: int = 500, tol: float = 1e-7) -> PLSFit:
    cols = [c for b in blocks.values() for c in b]
    means, sds = data[cols].mean(), data[cols].std(ddof=1)
    Z = (data[cols] - means) / sds
    lvs = list(blocks)
    Xb = {lv: Z[blocks[lv]].to_numpy(float) for lv in lvs}
    n = len(data)
    w = {lv: np.ones(len(blocks[lv])) for lv in lvs}
    Y = {lv: _std(Xb[lv] @ w[lv]) for lv in lvs}
    preds = {lv: [a for a, b in paths if b == lv] for lv in lvs}
    succs = {lv: [b for a, b in paths if a == lv] for lv in lvs}
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        proxies = {}
        for lv in lvs:
            z = np.zeros(n)
            if preds[lv]:
                P = np.column_stack([Y[p] for p in preds[lv]])
                beta = _ols(Y[lv], P)
                z += P @ beta
            for s in succs[lv]:
                z += np.corrcoef(Y[lv], Y[s])[0, 1] * Y[s]
            proxies[lv] = _std(z) if z.std() > 0 else Y[lv]
        new_w = {}
        for lv in lvs:
            wv = Xb[lv].T @ proxies[lv] / (n - 1) if Xb[lv].shape[1] > 1 else np.ones(1)
            s = Xb[lv] @ wv
            wv = wv / s.std(ddof=1)
            new_w[lv] = wv
        delta = max(np.max(np.abs(new_w[lv] - w[lv])) for lv in lvs)
        w = new_w
        Y = {lv: Xb[lv] @ w[lv] for lv in lvs}
        if delta < tol:
            converged = True
            break
    loadings = {}
    for lv in lvs:
        lo = np.array([np.corrcoef(Xb[lv][:, j], Y[lv])[0, 1] for j in range(Xb[lv].shape[1])])
        if lo.sum() < 0:  # sign indeterminacy: orient so that loadings are positive on balance
            w[lv], Y[lv], lo = -w[lv], -Y[lv], -lo
        loadings[lv] = lo
    scores = pd.DataFrame(Y, index=data.index)
    coefs, r2 = {}, {}
    for lv in lvs:
        if preds[lv]:
            P = scores[preds[lv]].to_numpy()
            beta = _ols(scores[lv].to_numpy(), P)
            for p, b in zip(preds[lv], beta):
                coefs[(p, lv)] = float(b)
            resid = scores[lv].to_numpy() - P @ beta
            r2[lv] = float(1 - resid.var(ddof=1) / scores[lv].var(ddof=1))
    return PLSFit(blocks, paths, means, sds, w, loadings, scores, coefs, r2, it, converged)


def f_squared(scores: pd.DataFrame, target: str, predictors: list[str]) -> dict[str, float]:
    def r2(cols: list[str]) -> float:
        P = scores[cols].to_numpy()
        y = scores[target].to_numpy()
        beta = _ols(y, P)
        return 1 - (y - P @ beta).var(ddof=1) / y.var(ddof=1)
    full = r2(predictors)
    return {p: float((full - r2([q for q in predictors if q != p])) / (1 - full)) for p in predictors}


def srmr_saturated(data: pd.DataFrame, fit: PLSFit) -> float:
    """SRMR of the saturated model: implied r_ij = l_i l_j r(LV_a, LV_b) (r(LV_a, LV_a) = 1)."""
    items, lam, owner = [], [], []
    for lv, cols in fit.blocks.items():
        if len(cols) < 2 and len(fit.blocks) > 1 and lv.startswith("INT"):
            continue
        items += cols
        lam += list(fit.loadings[lv])
        owner += [lv] * len(cols)
    R = data[items].corr().to_numpy()
    lvR = fit.scores.corr()
    lam = np.array(lam)
    p = len(items)
    implied = np.empty((p, p))
    for i in range(p):
        for j in range(p):
            implied[i, j] = lam[i] * lam[j] * (1.0 if owner[i] == owner[j] else lvR.loc[owner[i], owner[j]])
    il = np.tril_indices(p, -1)
    return float(np.sqrt(np.mean((R[il] - implied[il]) ** 2)))
