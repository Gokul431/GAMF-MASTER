"""RO3 - ADOPT -> IMPACT -> JOBSAT with INFOSEC moderation, PLS-SEM, SO 2025 (Amendment 2, H3a-H3d)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gamf.analysis.common import PROCESSED_DIR, SEED, SO_LABEL, TestLog, holm, save_table
from gamf.analysis.pls import f_squared, fit_pls, srmr_saturated

IMP = [f"IMP{i}" for i in range(1, 8)]
BLOCKS = {"ADOPT": ["USE", "SDLC", "AGENT"], "IMPACT": IMP, "JOBSAT": ["JOBSAT"], "INFOSEC": ["INFOSEC"]}
PATHS = [("ADOPT", "IMPACT"), ("INFOSEC", "IMPACT"), ("ADOPT", "JOBSAT"), ("IMPACT", "JOBSAT")]
N_BOOT = 5000


def estimate(df: pd.DataFrame) -> dict:
    a = fit_pls(df, BLOCKS, PATHS)
    d2 = df.copy()
    d2["INTx"] = a.scores["ADOPT"].to_numpy() * a.scores["INFOSEC"].to_numpy()
    b = fit_pls(d2, BLOCKS | {"INT": ["INTx"]}, PATHS + [("INT", "IMPACT")])
    c = b.coefs
    est = {"a: ADOPT->IMPACT": c[("ADOPT", "IMPACT")], "b: IMPACT->JOBSAT": c[("IMPACT", "JOBSAT")],
           "c': ADOPT->JOBSAT (direct)": c[("ADOPT", "JOBSAT")], "ab: indirect ADOPT->IMPACT->JOBSAT": c[("ADOPT", "IMPACT")] * c[("IMPACT", "JOBSAT")],
           "INFOSEC->IMPACT": c[("INFOSEC", "IMPACT")], "ADOPTxINFOSEC->IMPACT (moderation)": c[("INT", "IMPACT")]}
    return {"A": a, "B": b, "data2": d2, "est": est}


def q2(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, float]:
    sse, sso = {"IMPACT": 0.0, "JOBSAT": 0.0}, {"IMPACT": 0.0, "JOBSAT": 0.0}
    for _ in range(10):
        folds = np.array_split(rng.permutation(len(df)), 10)
        for k in range(10):
            te = df.iloc[folds[k]].copy()
            m = estimate(df.iloc[np.concatenate([folds[j] for j in range(10) if j != k])])
            sa = m["A"].score(te)
            te["INTx"] = sa["ADOPT"].to_numpy() * sa["INFOSEC"].to_numpy()
            sc = m["B"].score(te)
            for t in sse:
                yhat = sum(m["B"].coefs[(p, t)] * sc[p] for p in m["B"].predecessors(t))
                sse[t] += float(((sc[t] - yhat) ** 2).sum())
                sso[t] += float((sc[t] ** 2).sum())
    return {t: 1 - sse[t] / sso[t] for t in sse}


def main() -> None:
    log = TestLog("RO3_pls", SO_LABEL)
    rng = np.random.default_rng(SEED)
    cols = [c for b in BLOCKS.values() for c in b]
    d = pd.read_parquet(PROCESSED_DIR / "SO2025_reframed.parquet").dropna(subset=cols).reset_index(drop=True)
    n = len(d)
    m = estimate(d)
    draws: dict[str, list[float]] = {k: [] for k in m["est"]}
    for _ in range(N_BOOT):
        e = estimate(d.iloc[rng.integers(0, n, n)].reset_index(drop=True))["est"]
        for k2, v in e.items():
            draws[k2].append(v)
    rows = []
    for k2, v in m["est"].items():
        dr = np.array(draws[k2])
        lo, hi = np.percentile(dr, [2.5, 97.5])
        rows.append({"path": k2, "estimate": v, "boot_se": dr.std(ddof=1), "ci_low": lo, "ci_high": hi,
                     "p_value": min(1.0, 2 * min(np.mean(dr <= 0), np.mean(dr >= 0)))})
    paths = pd.DataFrame(rows)
    sc = m["B"].scores
    f2 = f_squared(sc, "IMPACT", ["ADOPT", "INFOSEC", "INT"]) | {k + "_J": v for k, v in f_squared(sc, "JOBSAT", ["ADOPT", "IMPACT"]).items()}
    paths["f2"] = paths["path"].map({"a: ADOPT->IMPACT": f2["ADOPT"], "INFOSEC->IMPACT": f2["INFOSEC"], "ADOPTxINFOSEC->IMPACT (moderation)": f2["INT"],
                                     "c': ADOPT->JOBSAT (direct)": f2["ADOPT_J"], "b: IMPACT->JOBSAT": f2["IMPACT_J"]})
    paths["n"] = n
    save_table(paths, "RO3_paths", SO_LABEL)
    qq = q2(d, rng)
    srmr = srmr_saturated(d, m["A"])
    fitq = pd.DataFrame([{"construct": t, "R2": m["B"].r2[t], "Q2_predict": qq[t]} for t in ("IMPACT", "JOBSAT")])
    fitq["SRMR_saturated"] = srmr
    save_table(fitq, "RO3_r2_q2_srmr", SO_LABEL)
    save_table(pd.DataFrame([{"construct": lv, "indicator": i, "loading": l} for lv, c in m["A"].blocks.items() for i, l in zip(c, m["A"].loadings[lv])]),
               "RO3_outer_loadings", SO_LABEL)

    hyp = {"H3a": ("a: ADOPT->IMPACT", 1), "H3b": ("b: IMPACT->JOBSAT", 1), "H3c": ("ab: indirect ADOPT->IMPACT->JOBSAT", 1),
           "H3d": ("ADOPTxINFOSEC->IMPACT (moderation)", -1)}
    pr = paths.set_index("path")
    adj = holm([pr.loc[p, "p_value"] for p, _ in hyp.values()])
    for (h, (p, sign)), pa in zip(hyp.items(), adj):
        r = pr.loc[p]
        ok = r["ci_low"] > 0 if sign > 0 else r["ci_high"] < 0
        log.add(objective="RO3", hypothesis=h, test=f"{p} (5,000 bootstrap)", estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                p_value=r["p_value"], criterion=("positive" if sign > 0 else "negative") + ", 95% CI excludes 0",
                status="supported" if ok else "not supported", n=n, notes=f"Holm p={pa:.4g}; f2={r['f2'] if pd.notna(r['f2']) else 'n/a'}")
    for k2 in ("c': ADOPT->JOBSAT (direct)", "INFOSEC->IMPACT"):
        r = pr.loc[k2]
        log.add(objective="RO3", hypothesis="-", test=k2, estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"], p_value=r["p_value"], status="descriptive", n=n)
    for _, r in fitq.iterrows():
        log.add(objective="RO3", hypothesis="-", test=f"R2 / Q2_predict {r['construct']}", estimate=r["R2"], status="descriptive", n=n, notes=f"Q2={r['Q2_predict']:.4f}")
    log.add(objective="RO3", hypothesis="-", test="SRMR (saturated)", estimate=srmr, criterion="< .08", status="descriptive", n=n)
    log.save()
    print("n =", n); print(paths.round(4).to_string(index=False)); print(fitq.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
