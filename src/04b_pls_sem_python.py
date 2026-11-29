"""Step 4b - O3 PLS-SEM, Python fallback (analysis_plan.md, O3: H3a-H3d).

The pre-specified estimator is seminr in R (04_pls_sem.R). R is not installed on the analysis machine, so
this script re-implements the same specification and is recorded as a deviation (see Amendments in
analysis_plan.md). Results from this script are labelled estimator = "python-fallback".

Specification (firm level):
    Stage 1  lower-order constructs D1-D5, D7 (Mode A) -> DELIV, PERF; D6 -> DELIV; DELIV -> PERF
    Stage 2  MAT measured by the stage-1 scores of D1-D5, D7 (disjoint two-stage higher-order construct)
             MAT -> DELIV, D6 -> DELIV, MAT -> PERF, DELIV -> PERF
    Stage 3  interaction (two-stage): INT = MAT x D6 (standardized scores from stage 2) -> DELIV
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gamf.analysis.common import CONSTRUCTS, FIRM_COL, PROCESSED_DIR, SEED, SURVEY_LABEL, TestLog, holm, save_table
from gamf.analysis.pls import f_squared, fit_pls, srmr_saturated

N_BOOT, N_BOOT_SENS, FOLDS, REPS, MIN_FIRMS = 5000, 1000, 10, 10, 100
LOCS6 = ["D1", "D2", "D3", "D4", "D5", "D7"]
ESTIMATOR = "python-fallback (deviation: R/seminr unavailable)"


def estimate(df: pd.DataFrame, include_d6: bool = False) -> dict:
    locs = LOCS6 + (["D6"] if include_d6 else [])
    moderation = not include_d6
    b1 = {c: CONSTRUCTS[c] for c in locs + (["D6"] if moderation else [])} | {"DELIV": CONSTRUCTS["DELIV"], "PERF": CONSTRUCTS["PERF"]}
    p1 = [(c, "DELIV") for c in locs] + [(c, "PERF") for c in locs] + [("DELIV", "PERF")]
    if moderation:
        p1.append(("D6", "DELIV"))
    s1 = fit_pls(df, b1, p1)
    d2 = df.copy()
    for c in locs:
        d2[f"S_{c}"] = s1.scores[c].to_numpy()
    b2 = {"MAT": [f"S_{c}" for c in locs], "DELIV": CONSTRUCTS["DELIV"], "PERF": CONSTRUCTS["PERF"]}
    p2 = [("MAT", "DELIV"), ("MAT", "PERF"), ("DELIV", "PERF")]
    if moderation:
        b2["D6"] = CONSTRUCTS["D6"]
        p2.append(("D6", "DELIV"))
    sA = fit_pls(d2, b2, p2)
    out = {"s1": s1, "sA": sA, "data2": d2, "locs": locs}
    final = sA
    if moderation:
        d2["INT_MATxD6"] = sA.scores["MAT"].to_numpy() * sA.scores["D6"].to_numpy()
        b3 = b2 | {"INT": ["INT_MATxD6"]}
        final = fit_pls(d2, b3, p2 + [("INT", "DELIV")])
    out["final"] = final
    c = final.coefs
    out["est"] = {
        "a: MAT->DELIV": c[("MAT", "DELIV")],
        "b: DELIV->PERF": c[("DELIV", "PERF")],
        "c': MAT->PERF (direct)": c[("MAT", "PERF")],
        "ab: indirect MAT->DELIV->PERF": c[("MAT", "DELIV")] * c[("DELIV", "PERF")],
    }
    if moderation:
        out["est"]["D6->DELIV"] = c[("D6", "DELIV")]
        out["est"]["MATxD6->DELIV (moderation)"] = c[("INT", "DELIV")]
    return out


def score_holdout(model: dict, hold: pd.DataFrame) -> pd.DataFrame:
    h = hold.copy()
    s1 = model["s1"].score(h)
    for c in model["locs"]:
        h[f"S_{c}"] = s1[c].to_numpy()
    if "INT" in model["final"].blocks:
        sa = model["sA"].score(h)
        h["INT_MATxD6"] = sa["MAT"].to_numpy() * sa["D6"].to_numpy()
    return model["final"].score(h)


def q2_predict(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, float]:
    """Construct-level Q2_predict, direct-antecedent technique, 10-fold x 10 repetitions."""
    sse = {"DELIV": 0.0, "PERF": 0.0}
    sso = {"DELIV": 0.0, "PERF": 0.0}
    n = len(df)
    for _ in range(REPS):
        folds = np.array_split(rng.permutation(n), FOLDS)
        for k in range(FOLDS):
            test = df.iloc[folds[k]]
            train = df.iloc[np.concatenate([folds[j] for j in range(FOLDS) if j != k])]
            m = estimate(train)
            sc = score_holdout(m, test)
            c = m["final"].coefs
            for target in ("DELIV", "PERF"):
                preds = m["final"].predecessors(target)
                yhat = sum(c[(p, target)] * sc[p] for p in preds)
                sse[target] += float(((sc[target] - yhat) ** 2).sum())
                sso[target] += float((sc[target] ** 2).sum())  # training mean of scores is 0
    return {t: 1 - sse[t] / sso[t] for t in sse}


def boot_summary(name: str, point: float, draws: np.ndarray) -> dict:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))
    return {"path": name, "estimate": point, "boot_mean": draws.mean(), "boot_se": draws.std(ddof=1),
            "ci_low": lo, "ci_high": hi, "p_value": min(1.0, p)}


def bootstrap(df: pd.DataFrame, n_boot: int, rng: np.random.Generator, include_d6: bool = False, cluster: pd.Series | None = None) -> dict[str, np.ndarray]:
    draws: dict[str, list[float]] = {}
    if cluster is not None:
        ids = cluster.unique()
        rows_of = {g: np.where(cluster.to_numpy() == g)[0] for g in ids}
    for _ in range(n_boot):
        if cluster is None:
            idx = rng.integers(0, len(df), len(df))
        else:
            idx = np.concatenate([rows_of[g] for g in rng.choice(ids, len(ids), replace=True)])
        e = estimate(df.iloc[idx].reset_index(drop=True), include_d6)["est"]
        for k, v in e.items():
            draws.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in draws.items()}


def main() -> None:
    log = TestLog("O3_pls_sem", SURVEY_LABEL)
    rng = np.random.default_rng(SEED)
    firm = pd.read_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_firm_items.parquet").dropna().reset_index(drop=True)
    n = len(firm)
    exploratory = n < MIN_FIRMS

    model = estimate(firm)
    final = model["final"]
    draws = bootstrap(firm, N_BOOT, rng)
    paths = pd.DataFrame([boot_summary(k, v, draws[k]) for k, v in model["est"].items()])
    f2 = f_squared(final.scores, "DELIV", ["MAT", "D6", "INT"]) | {f"{k} (PERF)": v for k, v in f_squared(final.scores, "PERF", ["MAT", "DELIV"]).items()}
    f2_map = {"a: MAT->DELIV": f2["MAT"], "D6->DELIV": f2["D6"], "MATxD6->DELIV (moderation)": f2["INT"],
              "c': MAT->PERF (direct)": f2["MAT (PERF)"], "b: DELIV->PERF": f2["DELIV (PERF)"]}
    paths["f2"] = paths["path"].map(f2_map)
    paths["estimator"] = ESTIMATOR
    paths["n_firms"] = n
    save_table(paths, "O3_paths")

    q2 = q2_predict(firm, rng)
    srmr = srmr_saturated(model["data2"], model["sA"])
    fitq = pd.DataFrame([{"construct": t, "R2": final.r2[t], "Q2_predict": q2[t]} for t in ("DELIV", "PERF")])
    fitq["SRMR_saturated_stage2"] = srmr
    fitq["converged_all_stages"] = model["s1"].converged and model["sA"].converged and final.converged
    save_table(fitq, "O3_r2_q2_srmr")
    lo_rows = [{"stage": st, "construct": lv, "indicator": ind, "loading": l}
               for st, f in (("stage1", model["s1"]), ("stage2", model["sA"])) for lv, cols in f.blocks.items()
               for ind, l in zip(cols, f.loadings[lv])]
    save_table(pd.DataFrame(lo_rows), "O3_outer_loadings")

    hyp = {"H3a": ("a: MAT->DELIV", "positive, 95% CI excludes 0"), "H3b": ("b: DELIV->PERF", "positive, 95% CI excludes 0"),
           "H3c": ("ab: indirect MAT->DELIV->PERF", "positive, 95% CI excludes 0"),
           "H3d": ("MATxD6->DELIV (moderation)", "positive, 95% CI excludes 0")}
    rows = paths.set_index("path")
    adj = holm([rows.loc[p, "p_value"] for p, _ in hyp.values()])
    for (h, (p, crit)), p_adj in zip(hyp.items(), adj):
        r = rows.loc[p]
        ok = r["ci_low"] > 0
        log.add(objective="O3", hypothesis=h, test=f"{p} (5,000 bootstrap)", estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                p_value=r["p_value"], criterion=crit, status="supported" if ok else "not supported", n=n,
                notes=f"Holm-adjusted p={p_adj:.4g}; f2={r['f2'] if pd.notna(r['f2']) else 'n/a'}; estimator={ESTIMATOR}; exploratory={exploratory}")
    for k in ("c': MAT->PERF (direct)", "D6->DELIV"):
        r = rows.loc[k]
        log.add(objective="O3", hypothesis="-", test=k, estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"], p_value=r["p_value"], status="descriptive", n=n)
    for _, r in fitq.iterrows():
        log.add(objective="O3", hypothesis="-", test=f"R2 {r['construct']}", estimate=r["R2"], status="descriptive", n=n)
        log.add(objective="O3", hypothesis="-", test=f"Q2_predict {r['construct']} (construct level, DA, 10x10)", estimate=r["Q2_predict"],
                criterion="> 0 = predictive relevance", status="descriptive", n=n)
    log.add(objective="O3", hypothesis="-", test="SRMR (saturated, stage 2)", estimate=srmr, criterion="< 0.08", status="descriptive", n=n,
            notes="meets threshold" if srmr < 0.08 else "exceeds threshold")

    # Sensitivity analyses (not confirmatory)
    sens_rows = []
    m7 = estimate(firm, include_d6=True)
    d7 = bootstrap(firm, N_BOOT_SENS, rng, include_d6=True)
    for k, v in m7["est"].items():
        sens_rows.append({"analysis": "Maturity includes D6 (no moderation), firm level"} | boot_summary(k, v, d7[k]))
    resp = pd.read_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_items_imputed.parquet").dropna().reset_index(drop=True)
    mr = estimate(resp)
    dr = bootstrap(resp, N_BOOT_SENS, rng, cluster=resp[FIRM_COL])
    for k, v in mr["est"].items():
        sens_rows.append({"analysis": f"Respondent level (n={len(resp)}), firm-cluster bootstrap"} | boot_summary(k, v, dr[k]))
    sens = pd.DataFrame(sens_rows)
    save_table(sens, "O3_sensitivity")
    for _, r in sens.iterrows():
        log.add(objective="O3", hypothesis="sensitivity", test=f"{r['analysis']}: {r['path']}", estimate=r["estimate"],
                ci_low=r["ci_low"], ci_high=r["ci_high"], p_value=r["p_value"], status="descriptive")
    log.save()
    print(paths[["path", "estimate", "ci_low", "ci_high", "p_value", "f2"]].round(4).to_string(index=False))
    print(fitq.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
