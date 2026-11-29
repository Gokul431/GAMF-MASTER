"""Step 7 - O5 Trust-use gap drivers in SO 2025 (analysis_plan.md, O5: H5a-H5d).

LightGBM with fixed hyperparameters (no tuning), 5-fold GroupKFold by Country, baselines (mean, ridge),
country-cluster bootstrap CIs for out-of-fold R2, TreeSHAP importances. Real public data: label SO2025.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gamf.analysis.common import PROCESSED_DIR, SEED, SO_LABEL, TestLog, holm, save_table

PRIMARY = ["Age", "EdLevel", "WorkExp", "YearsCode", "DevType", "OrgSize", "ICorPM", "RemoteWork", "Industry", "LearnCodeAI"]
EXPLORATORY = PRIMARY + ["AIThreat", "AIComplex", "AIAgents"]
NUMERIC = {"WorkExp", "YearsCode"}
LGB_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
N_BOOT, N_SHAP = 1000, 5000


def prep(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = df[feats].copy()
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors="coerce") if c in NUMERIC else X[c].astype("category")
    return X


def oof_predictions(df: pd.DataFrame, feats: list[str]) -> dict[str, np.ndarray]:
    X, y, groups = prep(df, feats), df["gap"].to_numpy(), df["Country"].to_numpy()
    cat = [c for c in feats if c not in NUMERIC]
    num = [c for c in feats if c in NUMERIC]
    pred = {"LightGBM": np.zeros(len(df)), "Ridge": np.zeros(len(df)), "Mean": np.zeros(len(df))}
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(X.iloc[tr], y[tr])
        pred["LightGBM"][te] = m.predict(X.iloc[te])
        Xr = df[feats].copy()
        for c in cat:
            Xr[c] = Xr[c].astype(object).where(Xr[c].notna(), "Missing").astype(str)
        ridge = make_pipeline(
            ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
                               ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]),
            Ridge(alpha=1.0))
        ridge.fit(Xr.iloc[tr], y[tr])
        pred["Ridge"][te] = ridge.predict(Xr.iloc[te])
        pred["Mean"][te] = y[tr].mean()
    return pred


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def cluster_boot(df: pd.DataFrame, pred: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    y, countries = df["gap"].to_numpy(), df["Country"].to_numpy()
    ids = np.unique(countries)
    rows_of = {c: np.where(countries == c)[0] for c in ids}
    out = {"LightGBM": [], "Ridge": [], "diff": []}
    for _ in range(N_BOOT):
        idx = np.concatenate([rows_of[c] for c in rng.choice(ids, len(ids), replace=True)])
        a, b = r2(y[idx], pred["LightGBM"][idx]), r2(y[idx], pred["Ridge"][idx])
        out["LightGBM"].append(a)
        out["Ridge"].append(b)
        out["diff"].append(a - b)
    return {k: np.array(v) for k, v in out.items()}


def shap_importance(df: pd.DataFrame, feats: list[str], rng: np.random.Generator) -> pd.DataFrame:
    X = prep(df, feats)
    model = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, df["gap"].to_numpy())
    idx = rng.choice(len(X), min(N_SHAP, len(X)), replace=False)
    sv = shap.TreeExplainer(model).shap_values(X.iloc[idx])
    imp = pd.DataFrame({"variable": feats, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp["share_of_total"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    return imp


def pval(draws: np.ndarray) -> float:
    return float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))


def main() -> None:
    log = TestLog("O5_trust_gap", SO_LABEL)
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(PROCESSED_DIR / "SO2025_professionals.parquet").reset_index(drop=True)
    y = df["gap"].to_numpy()
    perf_rows, h_rows = [], []
    for set_name, feats in (("primary", PRIMARY), ("exploratory", EXPLORATORY)):
        pred = oof_predictions(df, feats)
        boots = cluster_boot(df, pred, rng)
        for model in ("LightGBM", "Ridge", "Mean"):
            p = pred[model]
            row = {"feature_set": set_name, "model": model, "oof_R2": r2(y, p), "oof_RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
                   "oof_MAE": float(np.mean(np.abs(y - p))), "n": len(y), "n_countries": int(df["Country"].nunique())}
            if model in boots:
                row["R2_ci_low"], row["R2_ci_high"] = np.percentile(boots[model], [2.5, 97.5])
            perf_rows.append(row)
        diff_lo, diff_hi = np.percentile(boots["diff"], [2.5, 97.5])
        perf_rows.append({"feature_set": set_name, "model": "LightGBM - Ridge", "oof_R2": r2(y, pred["LightGBM"]) - r2(y, pred["Ridge"]),
                          "R2_ci_low": diff_lo, "R2_ci_high": diff_hi, "n": len(y)})
        imp = shap_importance(df, feats, rng)
        save_table(imp, f"O5_shap_importance_{set_name}", SO_LABEL)
        if set_name == "primary":
            lo, hi = np.percentile(boots["LightGBM"], [2.5, 97.5])
            h_rows.append(("H5a", "LightGBM out-of-fold R2 > 0 (GroupKFold by country)", r2(y, pred["LightGBM"]), lo, hi, pval(boots["LightGBM"]), "R2 > 0 with 95% CI excluding 0"))
            h_rows.append(("H5b", "R2(LightGBM) - R2(ridge) > 0", r2(y, pred["LightGBM"]) - r2(y, pred["Ridge"]), diff_lo, diff_hi, pval(boots["diff"]), "difference > 0 with 95% CI excluding 0"))
            top = ", ".join(f"{r.variable} ({r.share_of_total:.0%})" for r in imp.head(5).itertuples())
        else:
            log.add(objective="O5", hypothesis="exploratory", test="Exploratory feature set: LightGBM OOF R2", estimate=r2(y, pred["LightGBM"]),
                    status="descriptive", n=len(y), notes="includes AI-attitude items; not a test of drivers; top: " +
                    ", ".join(f"{r.variable}" for r in imp.head(5).itertuples()))
    save_table(pd.DataFrame(perf_rows), "O5_model_performance", SO_LABEL)
    adj = holm([r[5] for r in h_rows])
    for (h, test, est, lo, hi, p, crit), pa in zip(h_rows, adj):
        log.add(objective="O5", hypothesis=h, test=test, estimate=est, ci_low=lo, ci_high=hi, p_value=p, criterion=crit,
                status="supported" if lo > 0 else "not supported", n=len(y),
                notes=f"Holm-adjusted p={pa:.4g}; country-cluster bootstrap ({N_BOOT}); fixed hyperparameters, no tuning")
    log.add(objective="O5", hypothesis="H5a", test="Top-5 SHAP drivers (primary set)", status="descriptive", notes=top)
    log.add(objective="O5", hypothesis="H5c", test="Driver agreement SO 2025 vs service-firm sample", status="not tested (blocked)",
            notes="GAMF questionnaire has no individual AI-trust item, so the gap cannot be computed in the service-firm sample")
    log.add(objective="O5", hypothesis="H5d", test="Driver stability 2023-2025", status="not tested (data unavailable)",
            notes="SO 2023 and 2024 files not present in dataset/")
    log.save()
    print(pd.DataFrame(perf_rows).round(4).to_string(index=False))
    print("Top-5 drivers (primary):", top)


if __name__ == "__main__":
    main()
