"""Maximum-likelihood confirmatory factor analysis with multigroup invariance constraints.

semopy fits groups independently (configural only), so metric and scalar invariance need cross-group
equality constraints. This module fits a simple-structure CFA (each item loads on one factor) by ML with a
mean structure, sharing parameters across groups as required:

    configural: loadings, intercepts, residual variances, factor (co)variances free per group; factor means 0
    metric:     loadings equal across groups
    scalar:     loadings and intercepts equal; factor means free in groups 2..G (group 1 fixed at 0)

Identification: first item of each factor has loading 1 (marker). Factor covariance matrices are
parameterised by their Cholesky factor (always positive semi-definite); residual variances by exp(t).
Fit statistics follow lavaan's ML conventions (chi-square = sum n_g * F_g).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

LEVELS = ("configural", "metric", "scalar")


@dataclass
class CFAResult:
    level: str
    chi2: float
    df: int
    cfi: float
    tli: float
    rmsea: float
    srmr: float
    n_total: int
    n_groups: int
    converged: bool
    message: str
    groups: list[dict]  # per group: Lambda, Phi, Theta, tau, kappa, Sigma, n

    def summary(self) -> dict:
        return {
            "level": self.level, "chi2": self.chi2, "df": self.df, "CFI": self.cfi, "TLI": self.tli,
            "RMSEA": self.rmsea, "SRMR": self.srmr, "N": self.n_total, "groups": self.n_groups,
            "converged": self.converged,
        }


class SimpleStructureCFA:
    def __init__(self, factor_items: dict[str, list[str]]):
        self.factors = list(factor_items)
        self.items = [i for f in self.factors for i in factor_items[f]]
        self.p, self.m = len(self.items), len(self.factors)
        self.item_factor = np.array([self.factors.index(f) for f in self.factors for _ in factor_items[f]])
        first = {}
        for j, f in enumerate(self.item_factor):
            first.setdefault(f, j)
        self.marker = np.zeros(self.p, dtype=bool)
        self.marker[list(first.values())] = True
        self.free_load = np.where(~self.marker)[0]
        self.tril = np.tril_indices(self.m)

    # ------------------------------------------------------------------ parameter layout
    def _layout(self, level: str, G: int) -> dict:
        nl, p, m, nL = len(self.free_load), self.p, self.m, len(self.tril[0])
        pos = 0
        lay = {"load": [], "theta": [], "L": [], "tau": [], "kappa": []}

        def take(k: int) -> slice:
            nonlocal pos
            s = slice(pos, pos + k)
            pos += k
            return s

        shared_load = take(nl) if level in ("metric", "scalar") else None
        shared_tau = take(p) if level == "scalar" else None
        for g in range(G):
            lay["load"].append(shared_load if shared_load is not None else take(nl))
            lay["tau"].append(shared_tau if shared_tau is not None else take(p))
            lay["theta"].append(take(p))
            lay["L"].append(take(nL))
            lay["kappa"].append(take(m) if (level == "scalar" and g > 0) else None)
        lay["n_params"] = pos
        return lay

    def _unpack(self, x: np.ndarray, lay: dict, g: int):
        lam = np.ones(self.p)
        lam[self.free_load] = x[lay["load"][g]]
        Lam = np.zeros((self.p, self.m))
        Lam[np.arange(self.p), self.item_factor] = lam
        Lc = np.zeros((self.m, self.m))
        Lc[self.tril] = x[lay["L"][g]]
        Phi = Lc @ Lc.T
        theta = np.exp(x[lay["theta"][g]])
        tau = x[lay["tau"][g]]
        kappa = x[lay["kappa"][g]] if lay["kappa"][g] is not None else np.zeros(self.m)
        return Lam, Lc, Phi, theta, tau, kappa

    # ------------------------------------------------------------------ objective + gradient
    def _obj(self, x: np.ndarray, lay: dict, stats: list[tuple]) -> tuple[float, np.ndarray]:
        f_total, grad = 0.0, np.zeros_like(x)
        N = sum(n for n, _, _ in stats)
        for g, (n, S, mbar) in enumerate(stats):
            Lam, Lc, Phi, theta, tau, kappa = self._unpack(x, lay, g)
            Sigma = Lam @ Phi @ Lam.T + np.diag(theta)
            try:
                C = np.linalg.cholesky(Sigma)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros_like(x)
            W = np.linalg.inv(Sigma)
            mu = tau + Lam @ kappa
            d = mbar - mu
            logdet = 2.0 * np.sum(np.log(np.diag(C)))
            F = logdet + np.trace(S @ W) + d @ W @ d
            wn = n / N
            f_total += wn * F
            G = W - W @ (S + np.outer(d, d)) @ W  # dF/dSigma
            Wd = W @ d
            dLam = 2.0 * G @ Lam @ Phi - 2.0 * np.outer(Wd, kappa)
            dPhi = Lam.T @ G @ Lam
            dLc = 2.0 * dPhi @ Lc
            grad[lay["load"][g]] += wn * dLam[np.arange(self.p), self.item_factor][self.free_load]
            grad[lay["L"][g]] += wn * dLc[self.tril]
            grad[lay["theta"][g]] += wn * np.diag(G) * theta
            grad[lay["tau"][g]] += wn * (-2.0 * Wd)
            if lay["kappa"][g] is not None:
                grad[lay["kappa"][g]] += wn * (-2.0 * Lam.T @ Wd)
        return f_total, grad

    def _start(self, lay: dict, stats: list[tuple]) -> np.ndarray:
        x = np.zeros(lay["n_params"])
        for g, (n, S, mbar) in enumerate(stats):
            v = np.diag(S)
            x[lay["load"][g]] = 1.0
            x[lay["tau"][g]] = mbar
            x[lay["theta"][g]] = np.log(0.4 * v)
            Lc0 = np.diag(np.sqrt(0.6 * v[self.marker]))
            x[lay["L"][g]] = Lc0[self.tril]
        return x

    # ------------------------------------------------------------------ public API
    def fit(self, groups: list[np.ndarray], level: str = "configural") -> CFAResult:
        if level not in LEVELS:
            raise ValueError(level)
        stats = []
        for X in groups:
            X = np.asarray(X, dtype=float)
            n = len(X)
            mbar = X.mean(axis=0)
            S = np.cov(X, rowvar=False, bias=True)
            stats.append((n, S, mbar))
        G = len(stats)
        lay = self._layout(level, G)
        x0 = self._start(lay, stats)
        res = minimize(self._obj, x0, args=(lay, stats), jac=True, method="L-BFGS-B",
                       options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-13, "gtol": 1e-9})
        x = res.x
        N = sum(n for n, _, _ in stats)
        p = self.p
        chi2, chi2_b, srmr_num = 0.0, 0.0, 0.0
        out_groups = []
        for g, (n, S, mbar) in enumerate(stats):
            Lam, Lc, Phi, theta, tau, kappa = self._unpack(x, lay, g)
            Sigma = Lam @ Phi @ Lam.T + np.diag(theta)
            mu = tau + Lam @ kappa
            W = np.linalg.inv(Sigma)
            d = mbar - mu
            F = (np.linalg.slogdet(Sigma)[1] + np.trace(S @ W) - np.linalg.slogdet(S)[1] - p + d @ W @ d)
            chi2 += n * F
            chi2_b += n * (np.sum(np.log(np.diag(S))) - np.linalg.slogdet(S)[1])
            sd = np.sqrt(np.diag(S))
            r_cov = ((S - Sigma) / np.outer(sd, sd))[np.tril_indices(p)]
            r_mean = d / sd
            srmr_g = np.sqrt((np.sum(r_cov**2) + np.sum(r_mean**2)) / (len(r_cov) + p))
            srmr_num += n * srmr_g
            out_groups.append({"n": n, "Lambda": Lam, "Phi": Phi, "Theta": theta, "tau": tau, "kappa": kappa, "Sigma": Sigma})
        df = int(G * p * (p + 3) / 2 - lay["n_params"])
        df_b = int(G * p * (p - 1) / 2)
        cfi = 1.0 - max(chi2 - df, 0.0) / max(chi2_b - df_b, chi2 - df, 1e-12)
        tli = ((chi2_b / df_b) - (chi2 / df)) / ((chi2_b / df_b) - 1.0)
        rmsea = np.sqrt(max(chi2 - df, 0.0) / (df * N)) * np.sqrt(G)
        return CFAResult(level, float(chi2), df, float(cfi), float(tli), float(rmsea), float(srmr_num / N),
                         int(N), G, bool(res.success), str(res.message), out_groups)

    def standardized_loadings(self, result: CFAResult, group: int = 0) -> np.ndarray:
        g = result.groups[group]
        lam = g["Lambda"][np.arange(self.p), self.item_factor]
        phi_ff = np.diag(g["Phi"])[self.item_factor]
        return lam * np.sqrt(phi_ff) / np.sqrt(np.diag(g["Sigma"]))

    def factor_correlations(self, result: CFAResult, group: int = 0) -> np.ndarray:
        Phi = result.groups[group]["Phi"]
        s = np.sqrt(np.diag(Phi))
        return Phi / np.outer(s, s)
