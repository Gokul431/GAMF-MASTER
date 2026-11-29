"""Step 3 - O2 Maturity profiles (analysis_plan.md, O2: H2).

Firm-level D1-D7 (standardized). Gaussian mixtures (full, tied) and latent profile analysis (diag, spherical)
for K = 2..6, selected by the frozen rule; k-means for comparison. Every criterion's preferred K is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from gamf.analysis.common import DIMENSIONS, FIRM_COL, PROCESSED_DIR, SEED, SURVEY_LABEL, TestLog, save_table
from gamf.models.clustering import _fit_gmm, select_n_levels

K_RANGE = range(2, 7)
COV_TYPES = ("full", "tied", "diag", "spherical")
MODEL_NAME = {"full": "GMM (full)", "tied": "GMM (tied)", "diag": "LPA (diagonal)", "spherical": "LPA (spherical)"}
MIN_ENTROPY, MIN_STABILITY, MIN_CLASS, N_BOOT, MIN_FIRMS = 0.80, 0.75, 0.05, 100, 100


def main() -> None:
    log = TestLog("O2_profiles", SURVEY_LABEL)
    firm = pd.read_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_firm_scores.parquet").dropna(subset=DIMENSIONS)
    n = len(firm)
    X = StandardScaler().fit_transform(firm[DIMENSIONS].to_numpy(float))

    sweep, _ = select_n_levels(X, k_range=K_RANGE, covariance_types=COV_TYPES, n_boot=N_BOOT,
                               min_class_prop=MIN_CLASS, min_stability=MIN_STABILITY, seed=SEED)
    sweep["model"] = sweep["covariance_type"].map(MODEL_NAME)
    sweep["admissible"] = (sweep["entropy_r2"] >= MIN_ENTROPY) & (sweep["stability_ari_mean"] >= MIN_STABILITY) & (sweep["min_class_prop"] >= MIN_CLASS)
    save_table(sweep[["model", "k", "bic", "aic", "icl", "entropy_r2", "stability_ari_mean", "stability_ari_sd",
                      "min_class_prop", "silhouette", "admissible"]], "O2_model_sweep")

    if sweep["admissible"].any():
        chosen = sweep[sweep["admissible"]].sort_values("bic").iloc[0]
        rule_note = "lowest BIC among admissible solutions"
    else:
        chosen = sweep.sort_values("bic").iloc[0]
        rule_note = "NO solution met all admissibility criteria; lowest BIC overall shown (rule not satisfied)"
    k_sel, cov_sel = int(chosen["k"]), str(chosen["covariance_type"])

    prefs = pd.DataFrame([
        {"criterion": "BIC (lowest)", "k": int(sweep.loc[sweep["bic"].idxmin(), "k"]), "model": sweep.loc[sweep["bic"].idxmin(), "model"]},
        {"criterion": "Entropy R2 (highest)", "k": int(sweep.loc[sweep["entropy_r2"].idxmax(), "k"]), "model": sweep.loc[sweep["entropy_r2"].idxmax(), "model"]},
        {"criterion": "Bootstrap stability (highest ARI)", "k": int(sweep.loc[sweep["stability_ari_mean"].idxmax(), "k"]), "model": sweep.loc[sweep["stability_ari_mean"].idxmax(), "model"]},
        {"criterion": "Frozen selection rule", "k": k_sel, "model": MODEL_NAME[cov_sel]},
    ])
    prefs["agrees_with_rule"] = prefs["k"] == k_sel
    save_table(prefs, "O2_criteria_preferences")

    gmm = _fit_gmm(X, k_sel, cov_sel, SEED, n_init=30)
    labels = gmm.predict(X)
    firm["profile"] = labels
    # Order profiles by mean of D1-D7 so Profile 1 is the least mature
    order = firm.groupby("profile")[DIMENSIONS].mean().mean(axis=1).sort_values().index
    remap = {old: new + 1 for new, old in enumerate(order)}
    firm["profile"] = firm["profile"].map(remap)
    prof = firm.groupby("profile")[DIMENSIONS + ["DELIV", "PERF"]].mean()
    prof.insert(0, "n_firms", firm.groupby("profile").size())
    save_table(prof.reset_index(), "O2_profile_means")
    save_table(firm[[FIRM_COL, "profile"]], "O2_firm_profiles")

    km_rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(X)
        km_rows.append({"k": k, "silhouette": silhouette_score(X, km.labels_), "davies_bouldin": davies_bouldin_score(X, km.labels_),
                        "ARI_vs_selected": adjusted_rand_score(labels, km.labels_) if k == k_sel else np.nan})
    km_df = pd.DataFrame(km_rows)
    save_table(km_df, "O2_kmeans_comparison")

    log.add(objective="O2", hypothesis="-", test="Firms analysed", estimate=n, status="descriptive",
            notes=f"minimum {MIN_FIRMS}; exploratory={n < MIN_FIRMS}")
    for _, r in prefs.iterrows():
        log.add(objective="O2", hypothesis="H2", test=f"Preferred K: {r['criterion']}", estimate=r["k"], status="descriptive", notes=r["model"])
    log.add(objective="O2", hypothesis="H2", test="Five-profile structure (selected K = 5)", estimate=k_sel,
            criterion="selected K under frozen rule = 5", status="supported" if (k_sel == 5 and sweep["admissible"].any()) else "not supported", n=n,
            notes=f"selected {MODEL_NAME[cov_sel]} K={k_sel} ({rule_note}); BIC={chosen['bic']:.1f}, entropy={chosen['entropy_r2']:.3f}, "
                  f"stability ARI={chosen['stability_ari_mean']:.3f}, smallest class={chosen['min_class_prop']:.1%}; "
                  f"criteria disagree: {not prefs['agrees_with_rule'].all()}")
    km_sel = km_df.loc[km_df["k"] == k_sel].iloc[0]
    log.add(objective="O2", hypothesis="H2", test=f"k-means agreement at K={k_sel}", estimate=km_sel["ARI_vs_selected"], status="descriptive",
            notes=f"silhouette={km_sel['silhouette']:.3f}, DB={km_sel['davies_bouldin']:.3f}")
    log.save()
    print(prefs.to_string(index=False))
    print(log.records[-2].status, log.records[-2].notes)


if __name__ == "__main__":
    main()
