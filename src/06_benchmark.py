"""Step 6 - O4 Benchmark of GAMF respondents against weighted SO 2025 (analysis_plan.md, O4: H4a-H4c).

The frozen plan leaves the outcome mapping open (no GAMF trust item; GAMF use items are organization-level).
This script therefore refuses to compute any comparison until config/harmonisation_mapping.json has
"confirmed": true AND the outcome columns are filled in, which must be recorded as a dated amendment.
The estimation code (entropy balancing + Hedges' g with bootstrap CI) is complete and unit-tested.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from gamf.analysis.common import CONFIG_DIR, PROCESSED_DIR, SEED, SURVEY_LABEL, TestLog, save_table

N_BOOT, MIN_N = 2000, 100


def entropy_balance(X_target: np.ndarray, X_source: np.ndarray, max_iter: int = 1000) -> np.ndarray:
    """Hainmueller (2012) entropy balancing: weights on source rows whose weighted means equal target means."""
    target = X_target.mean(axis=0)
    Z = X_source - target

    def dual(lam: np.ndarray) -> tuple[float, np.ndarray]:
        a = Z @ lam
        amax = a.max()
        w = np.exp(a - amax)
        s = w.sum()
        return np.log(s) + amax, (Z * w[:, None]).sum(axis=0) / s

    res = minimize(dual, np.zeros(Z.shape[1]), jac=True, method="BFGS", options={"maxiter": max_iter, "gtol": 1e-10})
    a = Z @ res.x
    w = np.exp(a - a.max())
    return w / w.sum()


def hedges_g(x: np.ndarray, y: np.ndarray, wy: np.ndarray) -> float:
    """Standardized difference GAMF (x, unweighted) minus SO (y, weighted), small-sample corrected."""
    my = np.sum(wy * y)
    vy = np.sum(wy * (y - my) ** 2)
    n_eff = 1.0 / np.sum(wy**2)
    nx = len(x)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (n_eff - 1) * vy) / (nx + n_eff - 2))
    j = 1 - 3 / (4 * (nx + n_eff) - 9)
    return float(j * (x.mean() - my) / sp)


def main() -> None:
    log = TestLog("O4_benchmark", SURVEY_LABEL)
    mapping = json.loads((CONFIG_DIR / "harmonisation_mapping.json").read_text(encoding="utf-8"))
    outcomes = mapping["outcomes"]
    missing = [k for k, v in outcomes.items() if not v.get("gamf") or not v.get("so")]
    blocked = (not mapping.get("confirmed")) or bool(missing)
    hyps = {"H4a": "ai_use", "H4b": "ai_trust", "H4c": "productivity"}
    if blocked:
        reason = ("harmonisation not confirmed by amendment" if not mapping.get("confirmed") else "") + \
                 (f"; outcome mapping missing for {missing}" if missing else "")
        save_table(pd.DataFrame([{"hypothesis": h, "outcome": o, "status": "not tested (blocked)", "reason": reason.strip("; ")}
                                 for h, o in hyps.items()]), "O4_status")
        for h, o in hyps.items():
            log.add(objective="O4", hypothesis=h, test=f"Weighted comparison of {o} (entropy balancing, Hedges g)",
                    status="not tested (blocked)", notes=reason.strip("; ") + "; see config/harmonisation_mapping.json open_questions")
        log.save()
        print("O4 BLOCKED:", reason.strip("; "))
        return

    # ---- Runs only after a dated amendment confirms the mapping ----------------------------------------
    rng = np.random.default_rng(SEED)
    gamf = pd.read_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_respondents_clean.parquet")
    so = pd.read_parquet(PROCESSED_DIR / "SO2025_professionals.parquet")
    role_of_q01 = {o: k for k, v in mapping["role"].items() for o in v["gamf_Q01"]}
    gamf["role_h"] = gamf["Q01"].map(role_of_q01).fillna("Other")
    so["role_h"] = so["role_harmonised_PROPOSED"]
    gamf["exp_h"] = gamf["Q02"]
    so["exp_h"] = so["experience_band_PROPOSED"]
    gamf = gamf.dropna(subset=["exp_h"])
    so = so.dropna(subset=["exp_h"])
    cats = pd.get_dummies(pd.concat([gamf[["role_h", "exp_h"]], so[["role_h", "exp_h"]]]), drop_first=True).astype(float)
    Xg, Xs = cats.iloc[: len(gamf)].to_numpy(), cats.iloc[len(gamf):].to_numpy()
    w = entropy_balance(Xg, Xs)
    rows = []
    for h, o in hyps.items():
        x = pd.to_numeric(gamf[outcomes[o]["gamf"]], errors="coerce").dropna().to_numpy()
        y = pd.to_numeric(so[outcomes[o]["so"]], errors="coerce").to_numpy()
        ok = ~np.isnan(y)
        y, wy = y[ok], w[ok] / w[ok].sum()
        g = hedges_g(x, y, wy)
        boots = []
        for _ in range(N_BOOT):
            bx = x[rng.integers(0, len(x), len(x))]
            iy = rng.choice(len(y), len(y), replace=True, p=wy)
            boots.append(hedges_g(bx, y[iy], np.full(len(iy), 1 / len(iy))))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"hypothesis": h, "outcome": o, "hedges_g": g, "ci_low": lo, "ci_high": hi, "n_gamf": len(x), "n_so": len(y)})
        directional = h in ("H4a", "H4c")
        sup = (lo > 0) if directional else (lo > 0 or hi < 0)
        log.add(objective="O4", hypothesis=h, test=f"Hedges g, {o}", estimate=g, ci_low=lo, ci_high=hi,
                criterion="CI excludes 0" + (" and g > 0" if directional else ""), status="supported" if sup else "not supported",
                n=len(x), notes=f"exploratory={len(x) < MIN_N}; descriptive comparison, not causal")
    save_table(pd.DataFrame(rows), "O4_benchmark")
    log.save()


if __name__ == "__main__":
    main()
