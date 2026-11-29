"""Step 2 - O1 Instrument validation (analysis_plan.md, O1: H1a-H1f).

EFA on one half of firms, CFA + reliability/validity on the other half, invariance across firm-size bands on
the full sample. Every hypothesis is logged with its frozen decision rule, pass or fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import factor_analyzer.factor_analyzer as _fa_mod
from sklearn.utils import check_array as _check_array


def _check_array_compat(*args, **kwargs):
    # factor_analyzer 0.5.1 passes `force_all_finite`, renamed `ensure_all_finite` in scikit-learn >= 1.6.
    if "force_all_finite" in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _check_array(*args, **kwargs)


_fa_mod.check_array = _check_array_compat
from factor_analyzer import FactorAnalyzer  # noqa: E402
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupShuffleSplit

from gamf.analysis.cfa import SimpleStructureCFA
from gamf.analysis.common import (
    CONSTRUCTS,
    DIMENSIONS,
    FIRM_COL,
    ID_COL,
    PROCESSED_DIR,
    SEED,
    SURVEY_LABEL,
    TestLog,
    save_table,
)

MIN_HALF, MIN_GROUP = 200, 100
FIT_ACCEPT = {"CFI": 0.90, "TLI": 0.90, "RMSEA": 0.08, "SRMR": 0.08}
FIT_GOOD = {"CFI": 0.95, "TLI": 0.95, "RMSEA": 0.06, "SRMR": 0.08}


def parallel_analysis(X: np.ndarray, n_iter: int = 100, seed: int = SEED) -> tuple[int, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, p = X.shape
    real = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    sims = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1] for _ in range(n_iter)])
    thr = np.percentile(sims, 95, axis=0)
    above = real > thr
    k = int(np.argmin(above)) if not above.all() else p
    return k, real, thr


def cronbach_alpha(X: np.ndarray) -> float:
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def htmt(R: pd.DataFrame, a: list[str], b: list[str]) -> float:
    hetero = R.loc[a, b].abs().to_numpy().mean()
    def mono(items: list[str]) -> float:
        sub = R.loc[items, items].abs().to_numpy()
        return sub[np.triu_indices(len(items), 1)].mean()
    return float(hetero / np.sqrt(mono(a) * mono(b)))


def run_efa(X: pd.DataFrame, log: TestLog) -> None:
    n = len(X)
    kmo_items, kmo = calculate_kmo(X)
    chi2, p = calculate_bartlett_sphericity(X)
    k_pa, real, thr = parallel_analysis(X.to_numpy())
    save_table(pd.DataFrame({"component": range(1, len(real) + 1), "eigenvalue": real, "random_95th": thr}), "O1_parallel_analysis")
    log.add(objective="O1", hypothesis="H1a", test="KMO (EFA half)", estimate=kmo, criterion=">= 0.60 for factorability", status="descriptive", n=n)
    log.add(objective="O1", hypothesis="H1a", test="Bartlett sphericity (EFA half)", estimate=chi2, p_value=p, criterion="p < .05", status="descriptive", n=n)

    fa = FactorAnalyzer(n_factors=7, rotation="oblimin", method="minres")
    fa.fit(X)
    L = pd.DataFrame(fa.loadings_, index=X.columns, columns=[f"F{i + 1}" for i in range(7)])
    # Match factors to constructs by maximising summed |loadings| (Hungarian assignment)
    score = np.array([[L.loc[CONSTRUCTS[d]].iloc[:, j].abs().sum() for j in range(7)] for d in DIMENSIONS])
    rows, cols = linear_sum_assignment(-score)
    fmap = {DIMENSIONS[r]: L.columns[c] for r, c in zip(rows, cols)}
    checks = []
    for d in DIMENSIONS:
        for q in CONSTRUCTS[d]:
            own = L.loc[q, fmap[d]]
            cross = L.loc[q].drop(fmap[d]).abs().max()
            ok = abs(own) >= 0.40 and cross < 0.30 and L.loc[q].abs().idxmax() == fmap[d]
            checks.append({"item": q, "construct": d, "factor": fmap[d], "loading": own, "max_cross_loading": cross, "meets_rule": ok})
    chk = pd.DataFrame(checks)
    save_table(L.reset_index().rename(columns={"index": "item"}), "O1_efa_loadings")
    save_table(chk, "O1_efa_item_checks")
    n_ok = int(chk["meets_rule"].sum())
    supported = k_pa == 7 and n_ok == len(chk)
    status = "supported" if supported else ("partially supported" if (k_pa == 7 or n_ok >= len(chk) / 2) else "not supported")
    log.add(objective="O1", hypothesis="H1a", test="Parallel analysis factors retained", estimate=k_pa, criterion="= 7", status="supported" if k_pa == 7 else "not supported", n=n)
    log.add(objective="O1", hypothesis="H1a", test="7-factor structure (parallel analysis + loading rule)", estimate=n_ok,
            criterion="7 factors retained AND all 30 items load >= .40 on intended factor, no cross-loading >= .30",
            status=status, n=n, notes=f"{n_ok}/{len(chk)} items meet the loading rule; parallel analysis retained {k_pa}",
            extra={"exploratory_sample": n < MIN_HALF})


def run_cfa_reliability(Xc: pd.DataFrame, X_all_items: pd.DataFrame, log: TestLog) -> None:
    n = len(Xc)
    spec = {d: CONSTRUCTS[d] for d in DIMENSIONS}
    cfa = SimpleStructureCFA(spec)
    res = cfa.fit([Xc[cfa.items].to_numpy(float)])
    fit = res.summary()
    save_table(pd.DataFrame([fit]), "O1_cfa_fit")
    accept = fit["CFI"] >= FIT_ACCEPT["CFI"] and fit["TLI"] >= FIT_ACCEPT["TLI"] and fit["RMSEA"] <= FIT_ACCEPT["RMSEA"] and fit["SRMR"] <= FIT_ACCEPT["SRMR"]
    good = fit["CFI"] >= FIT_GOOD["CFI"] and fit["TLI"] >= FIT_GOOD["TLI"] and fit["RMSEA"] <= FIT_GOOD["RMSEA"] and fit["SRMR"] <= FIT_GOOD["SRMR"]
    for k in ("CFI", "TLI", "RMSEA", "SRMR"):
        op = ">=" if k in ("CFI", "TLI") else "<="
        log.add(objective="O1", hypothesis="H1b", test=f"CFA {k}", estimate=fit[k], criterion=f"{op} {FIT_ACCEPT[k]}", status="descriptive", n=n)
    log.add(objective="O1", hypothesis="H1b", test="CFA 7-factor fit (all four indices)", estimate=fit["CFI"],
            criterion="CFI>=.90, TLI>=.90, RMSEA<=.08, SRMR<=.08", status="supported" if accept else "not supported", n=n,
            notes=f"chi2={fit['chi2']:.2f}, df={fit['df']}; good-fit thresholds met: {good}; converged={fit['converged']}")

    # Reliability / validity for D1-D7 from the CFA; DELIV and PERF from their own one-factor CFAs (same half)
    std = cfa.standardized_loadings(res)
    loads = pd.Series(std, index=cfa.items)
    rows = []
    for c, items in CONSTRUCTS.items():
        if c in DIMENSIONS:
            lam = loads[items].to_numpy()
        else:
            one = SimpleStructureCFA({c: items})
            r1 = one.fit([X_all_items[items].to_numpy(float)])
            lam = one.standardized_loadings(r1)
        cr = lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam**2).sum())
        rows.append({"construct": c, "n_items": len(items), "alpha": cronbach_alpha(X_all_items[items].to_numpy(float)),
                     "CR": cr, "AVE": float(np.mean(lam**2)), "min_std_loading": float(lam.min()),
                     "role": "confirmatory" if c in DIMENSIONS else "reported for O3"})
    rel = pd.DataFrame(rows)
    save_table(rel, "O1_reliability_validity")
    save_table(loads.rename("std_loading").reset_index().rename(columns={"index": "item"}), "O1_cfa_standardized_loadings")
    conf = rel[rel["role"] == "confirmatory"]
    for _, r in rel.iterrows():
        hyp_ok_c = r["alpha"] >= 0.70 and r["CR"] > 0.70
        log.add(objective="O1", hypothesis="H1c", test=f"alpha & CR: {r['construct']}", estimate=r["CR"], criterion="alpha >= .70 and CR > .70",
                status=("supported" if hyp_ok_c else "not supported") if r["role"] == "confirmatory" else "descriptive", n=n,
                notes=f"alpha={r['alpha']:.3f}")
        log.add(objective="O1", hypothesis="H1d", test=f"AVE: {r['construct']}", estimate=r["AVE"], criterion="> .50",
                status=("supported" if r["AVE"] > 0.50 else "not supported") if r["role"] == "confirmatory" else "descriptive", n=n)
    for hyp, mask in (("H1c", (conf["alpha"] >= 0.70) & (conf["CR"] > 0.70)), ("H1d", conf["AVE"] > 0.50)):
        k = int(mask.sum())
        log.add(objective="O1", hypothesis=hyp, test=f"{hyp} across D1-D7", estimate=k, criterion="all 7 constructs pass",
                status="supported" if k == 7 else ("partially supported" if k > 0 else "not supported"), n=n, notes=f"{k}/7 constructs pass")

    # HTMT on item correlations of this half
    R = X_all_items[[q for qs in CONSTRUCTS.values() for q in qs]].corr()
    pairs = []
    names = list(CONSTRUCTS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append({"construct_a": a, "construct_b": b, "HTMT": htmt(R, CONSTRUCTS[a], CONSTRUCTS[b]),
                          "confirmatory_pair": a in DIMENSIONS and b in DIMENSIONS})
    ht = pd.DataFrame(pairs)
    ht["exceeds_0.85"] = ht["HTMT"] >= 0.85
    save_table(ht, "O1_htmt")
    conf_pairs = ht[ht["confirmatory_pair"]]
    bad = conf_pairs[conf_pairs["exceeds_0.85"]]
    log.add(objective="O1", hypothesis="H1e", test="HTMT all D1-D7 pairs < .85", estimate=float(conf_pairs["HTMT"].max()),
            criterion="every HTMT < .85", status="supported" if bad.empty else "not supported", n=n,
            notes="pairs >= .85: " + ("none" if bad.empty else "; ".join(f"{r.construct_a}-{r.construct_b}={r.HTMT:.3f}" for r in bad.itertuples())))


def run_invariance(items: pd.DataFrame, log: TestLog) -> None:
    spec = {d: CONSTRUCTS[d] for d in DIMENSIONS}
    cfa = SimpleStructureCFA(spec)
    bands = items["size_band"].value_counts()
    order = ["Small", "Medium", "Large"]
    groups = [b for b in order if b in bands.index]
    # Merge any band below the minimum with its neighbour (frozen rule)
    merged = {b: b for b in groups}
    sizes = {b: int(bands[b]) for b in groups}
    for b in list(groups):
        if sizes.get(b, 0) < MIN_GROUP and len(groups) > 2:
            idx = groups.index(b)
            nb = groups[idx - 1] if idx > 0 else groups[idx + 1]
            for k, v in merged.items():
                if v == b:
                    merged[k] = nb
            sizes[nb] += sizes.pop(b)
            groups.remove(b)
    band = items["size_band"].map(merged)
    exploratory = any(s < MIN_GROUP for s in sizes.values())
    data = [items.loc[band == g, cfa.items].to_numpy(float) for g in groups]
    rows, prev = [], None
    for lvl in ("configural", "metric", "scalar"):
        r = cfa.fit(data, lvl).summary()
        if prev is not None:
            r["delta_CFI"] = r["CFI"] - prev["CFI"]
            r["delta_RMSEA"] = r["RMSEA"] - prev["RMSEA"]
            r["holds"] = r["delta_CFI"] >= -0.010 and r["delta_RMSEA"] <= 0.015
        rows.append(r)
        prev = r
    inv = pd.DataFrame(rows)
    inv["groups_compared"] = ", ".join(f"{g} (n={sizes[g]})" for g in groups)
    save_table(inv, "O1_invariance")
    for r in rows[1:]:
        log.add(objective="O1", hypothesis="H1f", test=f"{r['level']} invariance", estimate=r["delta_CFI"],
                criterion="dCFI >= -.010 and dRMSEA <= .015 vs previous step", status="supported" if r["holds"] else "not supported",
                n=r["N"], notes=f"dRMSEA={r['delta_RMSEA']:.4f}; CFI={r['CFI']:.4f}; exploratory={exploratory}")
    metric_ok, scalar_ok = rows[1]["holds"], rows[2]["holds"]
    overall = "supported" if (metric_ok and scalar_ok) else ("partially supported" if metric_ok else "not supported")
    log.add(objective="O1", hypothesis="H1f", test="Scalar invariance across firm-size bands", estimate=rows[2]["delta_CFI"],
            criterion="configural -> metric -> scalar each hold", status=overall, n=rows[0]["N"],
            notes=f"configural CFI={rows[0]['CFI']:.4f}, RMSEA={rows[0]['RMSEA']:.4f}; groups: {inv['groups_compared'].iloc[0]}")


def main() -> None:
    log = TestLog("O1_psychometrics", SURVEY_LABEL)
    items = pd.read_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_items_imputed.parquet")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    efa_idx, cfa_idx = next(splitter.split(items, groups=items[FIRM_COL]))
    efa, cfa = items.iloc[efa_idx], items.iloc[cfa_idx]
    save_table(pd.DataFrame({ID_COL: items[ID_COL], "half": np.where(np.isin(np.arange(len(items)), efa_idx), "EFA", "CFA")}), "O1_split_assignment")
    log.add(objective="O1", hypothesis="-", test="Split sizes (EFA/CFA respondents)", estimate=len(efa), status="descriptive",
            notes=f"EFA n={len(efa)} ({efa[FIRM_COL].nunique()} firms); CFA n={len(cfa)} ({cfa[FIRM_COL].nunique()} firms); minimum per half {MIN_HALF}")
    mat = [q for d in DIMENSIONS for q in CONSTRUCTS[d]]
    run_efa(efa[mat], log)
    run_cfa_reliability(cfa, cfa, log)
    run_invariance(items, log)
    log.save()
    for r in log.records:
        if r.status not in ("descriptive",):
            print(f"{r.hypothesis:4} {r.status:20} {r.test} | est={r.estimate} | {r.notes}")


if __name__ == "__main__":
    main()
