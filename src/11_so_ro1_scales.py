"""RO1 - Validation of the developer-level IMPACT (7) and BARRIER (6) scales, SO 2025 (Amendment 2, H1a-H1f)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import factor_analyzer.factor_analyzer as _fa_mod
from sklearn.utils import check_array as _check_array


def _check_array_compat(*args, **kwargs):  # factor_analyzer 0.5.1 vs scikit-learn >= 1.6 (renamed argument)
    if "force_all_finite" in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _check_array(*args, **kwargs)


_fa_mod.check_array = _check_array_compat
from factor_analyzer import FactorAnalyzer  # noqa: E402
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from gamf.analysis.cfa import SimpleStructureCFA  # noqa: E402
from gamf.analysis.common import PROCESSED_DIR, SEED, SO_LABEL, TestLog, save_table  # noqa: E402

FIT = {"CFI": 0.90, "TLI": 0.90, "RMSEA": 0.08, "SRMR": 0.08}


def parallel_analysis(X: np.ndarray, n_iter: int = 100) -> tuple[int, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    n, p = X.shape
    real = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    sims = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1] for _ in range(n_iter)])
    thr = np.percentile(sims, 95, axis=0)
    above = real > thr
    return (int(np.argmin(above)) if not above.all() else p), real, thr


def alpha(X: np.ndarray) -> float:
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def htmt(R: pd.DataFrame, a: list[str], b: list[str]) -> float:
    mono = lambda it: R.loc[it, it].abs().to_numpy()[np.triu_indices(len(it), 1)].mean()  # noqa: E731
    return float(R.loc[a, b].abs().to_numpy().mean() / np.sqrt(mono(a) * mono(b)))


def main() -> None:
    log = TestLog("RO1_scales", SO_LABEL)
    d = pd.read_parquet(PROCESSED_DIR / "SO2025_reframed.parquet")
    names = json.loads((PROCESSED_DIR / "SO2025_item_names.json").read_text())
    spec = {"IMPACT": sorted(names["IMPACT"].values()), "BARRIER": sorted(names["BARRIER"].values())}
    items = spec["IMPACT"] + spec["BARRIER"]
    data = d.dropna(subset=items).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    half = rng.permutation(len(data)) < len(data) // 2
    efa, cfa_df = data[half], data[~half]
    log.add(objective="RO1", hypothesis="-", test="Sample (all 13 items answered)", estimate=len(data), status="descriptive",
            notes=f"EFA half n={len(efa)}, CFA half n={len(cfa_df)}")

    # H1a EFA
    X = efa[items]
    kmo = calculate_kmo(X)[1]
    chi2, p = calculate_bartlett_sphericity(X)
    k_pa, real, thr = parallel_analysis(X.to_numpy(float))
    save_table(pd.DataFrame({"component": range(1, len(real) + 1), "eigenvalue": real, "random_95th": thr}), "RO1_parallel_analysis", SO_LABEL)
    fa = FactorAnalyzer(n_factors=2, rotation="oblimin", method="minres").fit(X)
    L = pd.DataFrame(fa.loadings_, index=items, columns=["F1", "F2"])
    score = np.array([[L.loc[spec[s]].iloc[:, j].abs().sum() for j in range(2)] for s in spec])
    r, c = linear_sum_assignment(-score)
    fmap = {list(spec)[i]: L.columns[j] for i, j in zip(r, c)}
    rows = []
    for s, its in spec.items():
        for q in its:
            own, cross = L.loc[q, fmap[s]], L.loc[q].drop(fmap[s]).abs().max()
            rows.append({"item": q, "scale": s, "loading": own, "cross_loading": cross, "meets_rule": abs(own) >= 0.40 and cross < 0.30})
    chk = pd.DataFrame(rows)
    stmt = {v: k for grp in ("IMPACT", "BARRIER") for k, v in names[grp].items()}
    chk["statement"] = chk["item"].map(stmt)
    save_table(chk, "RO1_efa_loadings", SO_LABEL)
    n_ok = int(chk["meets_rule"].sum())
    log.add(objective="RO1", hypothesis="H1a", test="KMO / Bartlett", estimate=kmo, p_value=p, status="descriptive", n=len(efa))
    log.add(objective="RO1", hypothesis="H1a", test="Two-factor structure (parallel analysis + loading rule)", estimate=n_ok,
            criterion="PA retains 2 AND all 13 items load >= .40, no cross-loading >= .30",
            status="supported" if (k_pa == 2 and n_ok == 13) else ("partially supported" if (k_pa == 2 or n_ok >= 7) else "not supported"),
            n=len(efa), notes=f"parallel analysis retained {k_pa}; {n_ok}/13 items meet loading rule; failing: "
                              + (", ".join(chk.loc[~chk.meets_rule, "item"]) or "none"))

    # H1b-H1e CFA half
    model = SimpleStructureCFA(spec)
    res = model.fit([cfa_df[model.items].to_numpy(float)])
    fit = res.summary()
    save_table(pd.DataFrame([fit]), "RO1_cfa_fit", SO_LABEL)
    ok = fit["CFI"] >= FIT["CFI"] and fit["TLI"] >= FIT["TLI"] and fit["RMSEA"] <= FIT["RMSEA"] and fit["SRMR"] <= FIT["SRMR"]
    log.add(objective="RO1", hypothesis="H1b", test="CFA two-factor fit", estimate=fit["CFI"], criterion="CFI>=.90, TLI>=.90, RMSEA<=.08, SRMR<=.08",
            status="supported" if ok else "not supported", n=len(cfa_df),
            notes=f"chi2={fit['chi2']:.1f}, df={fit['df']}, TLI={fit['TLI']:.3f}, RMSEA={fit['RMSEA']:.3f}, SRMR={fit['SRMR']:.3f}")
    lam = pd.Series(model.standardized_loadings(res), index=model.items)
    save_table(lam.rename("std_loading").reset_index().rename(columns={"index": "item"}).assign(statement=lambda t: t["item"].map(stmt)),
               "RO1_cfa_loadings", SO_LABEL)
    rel = []
    for s, its in spec.items():
        l = lam[its].to_numpy()
        cr = l.sum() ** 2 / (l.sum() ** 2 + (1 - l**2).sum())
        rel.append({"scale": s, "items": len(its), "alpha": alpha(cfa_df[its].to_numpy(float)), "CR": cr, "AVE": float(np.mean(l**2)),
                    "min_loading": float(l.min())})
    rel = pd.DataFrame(rel)
    save_table(rel, "RO1_reliability", SO_LABEL)
    for _, x in rel.iterrows():
        log.add(objective="RO1", hypothesis="H1c", test=f"alpha & CR: {x['scale']}", estimate=x["CR"], criterion="alpha>=.70 and CR>.70",
                status="supported" if (x["alpha"] >= 0.70 and x["CR"] > 0.70) else "not supported", n=len(cfa_df), notes=f"alpha={x['alpha']:.3f}")
        log.add(objective="RO1", hypothesis="H1d", test=f"AVE: {x['scale']}", estimate=x["AVE"], criterion="> .50",
                status="supported" if x["AVE"] > 0.50 else "not supported", n=len(cfa_df), notes=f"min std loading={x['min_loading']:.3f}")
    R = cfa_df[items].corr()
    h = htmt(R, spec["IMPACT"], spec["BARRIER"])
    save_table(pd.DataFrame([{"pair": "IMPACT-BARRIER", "HTMT": h, "factor_correlation": model.factor_correlations(res)[0, 1]}]), "RO1_htmt", SO_LABEL)
    log.add(objective="RO1", hypothesis="H1e", test="HTMT IMPACT-BARRIER", estimate=h, criterion="< .85",
            status="supported" if h < 0.85 else "not supported", n=len(cfa_df))

    # H1f invariance across org-size bands (full sample)
    groups = ["Small", "Medium", "Large"]
    gd = [data.loc[data["org_band"] == g, model.items].to_numpy(float) for g in groups]
    rows, prev = [], None
    for lvl in ("configural", "metric", "scalar"):
        s = model.fit(gd, lvl).summary()
        if prev:
            s["delta_CFI"], s["delta_RMSEA"] = s["CFI"] - prev["CFI"], s["RMSEA"] - prev["RMSEA"]
            s["holds"] = s["delta_CFI"] >= -0.010 and s["delta_RMSEA"] <= 0.015
        rows.append(s)
        prev = s
    inv = pd.DataFrame(rows)
    inv["groups"] = ", ".join(f"{g} (n={len(x)})" for g, x in zip(groups, gd))
    save_table(inv, "RO1_invariance", SO_LABEL)
    for s in rows[1:]:
        log.add(objective="RO1", hypothesis="H1f", test=f"{s['level']} invariance", estimate=s["delta_CFI"], criterion="dCFI>=-.010, dRMSEA<=.015",
                status="supported" if s["holds"] else "not supported", n=s["N"], notes=f"dRMSEA={s['delta_RMSEA']:.4f}")
    st = "supported" if rows[1]["holds"] and rows[2]["holds"] else ("partially supported" if rows[1]["holds"] else "not supported")
    log.add(objective="RO1", hypothesis="H1f", test="Scalar invariance across org-size bands", estimate=rows[2]["delta_CFI"],
            criterion="metric and scalar steps hold", status=st, n=rows[0]["N"], notes=inv["groups"].iloc[0])
    log.save()
    print(chk.round(3)[["item", "scale", "loading", "cross_loading", "meets_rule"]].to_string(index=False))
    print("PA factors:", k_pa, "| fit:", {k: round(v, 4) if isinstance(v, float) else v for k, v in fit.items()})
    print(rel.round(3).to_string(index=False)); print("HTMT", round(h, 3)); print(inv[["level", "CFI", "RMSEA", "delta_CFI", "delta_RMSEA", "holds"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
