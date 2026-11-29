"""RO5 extensions - H5c (services vs product driver agreement) and H5d (2023-2025 stability) (Amendment 2).

Note: in H5c `Industry` is constant within each group by construction (it defines the groups), so it carries no
information and is excluded from both group models; recorded as a deviation in the report.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from gamf.analysis.common import PROCESSED_DIR, SEED, SO_LABEL, TestLog, save_table
from gamf.analysis.so import COMMON, NUMERIC, PRIMARY

PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=SEED, verbose=-1)


def prep(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = df[feats].copy()
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors="coerce") if c in NUMERIC else X[c].astype("category")
    return X


def importance(df: pd.DataFrame, feats: list[str], target: str, rng: np.random.Generator, n_shap: int = 3000) -> pd.Series:
    X = prep(df, feats)
    m = lgb.LGBMRegressor(**PARAMS).fit(X, df[target].to_numpy(float))
    idx = rng.choice(len(X), min(n_shap, len(X)), replace=False)
    sv = shap.TreeExplainer(m).shap_values(X.iloc[idx])
    return pd.Series(np.abs(sv).mean(axis=0), index=feats)


def main() -> None:
    log = TestLog("RO5_extensions", SO_LABEL)
    rng = np.random.default_rng(SEED)

    # H5c ---------------------------------------------------------------------------------------------------
    d = pd.read_parquet(PROCESSED_DIR / "SO2025_reframed.parquet").dropna(subset=["gap", "Country"])
    feats = [f for f in PRIMARY if f != "Industry"]
    groups = {g: d[d["group"] == g].reset_index(drop=True) for g in ("Services", "Product")}
    imp = {g: importance(x, feats, "gap", rng) for g, x in groups.items()}
    rho = spearmanr(imp["Services"], imp["Product"]).statistic
    boots = []
    for _ in range(100):
        bi = {g: importance(x.iloc[rng.integers(0, len(x), len(x))].reset_index(drop=True), feats, "gap", rng, 1500) for g, x in groups.items()}
        boots.append(spearmanr(bi["Services"], bi["Product"]).statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    tab = pd.DataFrame({"variable": feats, "importance_services": imp["Services"].values, "importance_product": imp["Product"].values})
    tab["rank_services"] = tab["importance_services"].rank(ascending=False)
    tab["rank_product"] = tab["importance_product"].rank(ascending=False)
    save_table(tab.sort_values("rank_product"), "RO5_H5c_driver_agreement", SO_LABEL)
    log.add(objective="RO5", hypothesis="H5c", test="Spearman rho of SHAP importances, services vs product", estimate=rho, ci_low=lo, ci_high=hi,
            criterion="rho > 0 with 95% CI excluding 0", status="supported" if lo > 0 else "not supported",
            n=sum(len(x) for x in groups.values()), notes=f"n services={len(groups['Services'])}, product={len(groups['Product'])}; "
            "Industry excluded (constant within groups); 100 bootstrap resamples")

    # H5d ---------------------------------------------------------------------------------------------------
    years = {y: pd.read_parquet(PROCESSED_DIR / f"SO{y}_harmonised.parquet") for y in (2023, 2024, 2025)}
    trend = []
    for y, x in years.items():
        m, s = x["gap_h"].mean(), x["gap_h"].std(ddof=1) / np.sqrt(len(x))
        trend.append({"year": y, "n": len(x), "mean_use_h": x["use_h"].mean(), "mean_trust": x["trust01"].mean(),
                      "mean_gap_h": m, "ci_low": m - 1.96 * s, "ci_high": m + 1.96 * s})
    save_table(pd.DataFrame(trend), "RO5_H5d_gap_trend", "SO2023-25")
    yimp = {y: importance(x, COMMON, "gap_h", rng) for y, x in years.items()}
    pairs, ok_all = [], True
    for y in (2023, 2024):
        rho_y = spearmanr(yimp[y], yimp[2025]).statistic
        top_y, top_25 = set(yimp[y].nlargest(5).index), set(yimp[2025].nlargest(5).index)
        overlap = len(top_y & top_25)
        ok = overlap >= 3 and rho_y >= 0.60
        ok_all &= ok
        pairs.append({"comparison": f"{y} vs 2025", "spearman_rho": rho_y, "top5_overlap": overlap, "meets_rule": ok,
                      f"top5_{y}": ", ".join(yimp[y].nlargest(5).index), "top5_2025": ", ".join(yimp[2025].nlargest(5).index)})
        log.add(objective="RO5", hypothesis="H5d", test=f"Driver stability {y} vs 2025", estimate=rho_y, criterion="top-5 overlap >= 3 AND rho >= .60",
                status="supported" if ok else "not supported", n=len(years[y]) + len(years[2025]), notes=f"top-5 overlap={overlap}/5", data_label="SO2023-25")
    save_table(pd.DataFrame(pairs), "RO5_H5d_stability", "SO2023-25")
    save_table(pd.DataFrame(yimp).reset_index().rename(columns={"index": "variable"}), "RO5_H5d_importances", "SO2023-25")
    log.add(objective="RO5", hypothesis="H5d", test="Driver stability 2023-2025 (both comparisons)", estimate=float(min(p["spearman_rho"] for p in pairs)),
            criterion="both comparisons meet rule", status="supported" if ok_all else ("partially supported" if any(p["meets_rule"] for p in pairs) else "not supported"),
            data_label="SO2023-25")
    for t in trend:
        log.add(objective="RO5", hypothesis="-", test=f"Mean harmonised gap {t['year']}", estimate=t["mean_gap_h"], ci_low=t["ci_low"], ci_high=t["ci_high"],
                status="descriptive", n=t["n"], data_label="SO2023-25")
    log.save()
    print("H5c rho", round(rho, 3), (round(lo, 3), round(hi, 3))); print(tab.sort_values("rank_product").round(4).to_string(index=False))
    print(pd.DataFrame(trend).round(4).to_string(index=False)); print(pd.DataFrame(pairs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
