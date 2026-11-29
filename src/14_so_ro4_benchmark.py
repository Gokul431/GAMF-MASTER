"""RO4 - IT-services vs product developers, entropy-balanced on role, experience and org size, SO 2025 (Amendment 2, H4a-H4c).

Descriptive comparison: balancing removes differences in the listed covariates only; it is not causal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gamf.analysis.common import PROCESSED_DIR, SEED, SO_LABEL, TestLog, holm, save_table
from gamf.analysis.so import entropy_balance, hedges_g

N_BOOT = 2000


def covariates(df: pd.DataFrame, top_roles: list[str]) -> pd.DataFrame:
    role = df["DevType"].where(df["DevType"].isin(top_roles), "Other").fillna("Other")
    exp = pd.cut(df["WorkExp"], [0, 3, 6, 10, 20, 200], labels=["1-3", "4-6", "7-10", "11-20", "21+"]).astype(str).replace("nan", "Missing")
    org = df["org_band"].fillna(df["OrgSize"].map(lambda s: "Freelancer" if isinstance(s, str) and s.startswith("Just me") else "Unknown"))
    return pd.get_dummies(pd.DataFrame({"role": role, "exp": exp, "org": org}), drop_first=True).astype(float)


def compare(sub: pd.DataFrame, outcome: str, rng: np.random.Generator, top_roles: list[str]) -> dict:
    sub = sub.dropna(subset=[outcome])
    X = covariates(sub, top_roles)
    s, p = (sub["group"] == "Services").to_numpy(), (sub["group"] == "Product").to_numpy()
    keep = X.columns[(X[s].std() > 0) | (X[p].std() > 0)]
    w = entropy_balance(X.loc[s, keep].to_numpy(), X.loc[p, keep].to_numpy())
    x, y = sub.loc[s, outcome].to_numpy(float), sub.loc[p, outcome].to_numpy(float)
    g = hedges_g(x, y, w)
    boots = []
    for _ in range(N_BOOT):
        bx = x[rng.integers(0, len(x), len(x))]
        iy = rng.choice(len(y), len(y), replace=True, p=w)
        boots.append(hedges_g(bx, y[iy], np.full(len(iy), 1 / len(iy))))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    max_imb = float(np.max(np.abs(X.loc[s, keep].mean().to_numpy() - (w[:, None] * X.loc[p, keep].to_numpy()).sum(0))))
    return {"outcome": outcome, "n_services": int(s.sum()), "n_product": int(p.sum()), "mean_services": x.mean(),
            "mean_product_unweighted": y.mean(), "mean_product_weighted": float(np.sum(w * y)), "hedges_g": g, "ci_low": lo, "ci_high": hi,
            "p_value": min(1.0, 2 * min(np.mean(np.array(boots) <= 0), np.mean(np.array(boots) >= 0))),
            "effective_n_product": float(1 / np.sum(w**2)), "max_covariate_imbalance_after": max_imb}


def main() -> None:
    log = TestLog("RO4_benchmark", SO_LABEL)
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(PROCESSED_DIR / "SO2025_reframed.parquet")
    d = d[d["group"].isin(["Services", "Product"])].reset_index(drop=True)
    top_roles = d["DevType"].value_counts().head(10).index.tolist()
    rows = [compare(d, o, rng, top_roles) for o in ("USE", "TRUST", "IMP6", "SDLC", "AGENT", "gap")]
    res = pd.DataFrame(rows)
    res["role"] = res["outcome"].map({"USE": "H4a", "TRUST": "H4b", "IMP6": "H4c (agent users)"}).fillna("descriptive")
    save_table(res, "RO4_benchmark", SO_LABEL)
    hyp = {"H4a": ("USE", "g > 0"), "H4b": ("TRUST", "two-sided"), "H4c": ("IMP6", "g > 0")}
    r = res.set_index("outcome")
    adj = holm([r.loc[o, "p_value"] for o, _ in hyp.values()])
    for (h, (o, crit)), pa in zip(hyp.items(), adj):
        x = r.loc[o]
        ok = x["ci_low"] > 0 if crit == "g > 0" else (x["ci_low"] > 0 or x["ci_high"] < 0)
        log.add(objective="RO4", hypothesis=h, test=f"Hedges g, services vs balanced product: {o}", estimate=x["hedges_g"], ci_low=x["ci_low"],
                ci_high=x["ci_high"], p_value=x["p_value"], criterion=f"95% CI excludes 0 ({crit})", status="supported" if ok else "not supported",
                n=int(x["n_services"] + x["n_product"]), notes=f"Holm p={pa:.4g}; services mean={x['mean_services']:.3f}, balanced product mean="
                f"{x['mean_product_weighted']:.3f}; effective n product={x['effective_n_product']:.0f}; descriptive, not causal")
    for o in ("SDLC", "AGENT", "gap"):
        x = r.loc[o]
        log.add(objective="RO4", hypothesis="-", test=f"Hedges g {o}", estimate=x["hedges_g"], ci_low=x["ci_low"], ci_high=x["ci_high"], p_value=x["p_value"], status="descriptive")
    log.save()
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
