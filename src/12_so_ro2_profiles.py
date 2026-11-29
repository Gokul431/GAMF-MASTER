"""RO2 - Developer GenAI-adoption profiles, SO 2025 (Amendment 2, H2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from gamf.analysis.common import PROCESSED_DIR, SEED, SO_LABEL, TestLog, save_table
from gamf.models.clustering import _fit_gmm, select_n_levels

IND = ["USE", "SDLC", "AGENT", "TRUST", "SENT"]
COV = ("full", "tied", "diag", "spherical")
NAME = {"full": "GMM (full)", "tied": "GMM (tied)", "diag": "LPA (diagonal)", "spherical": "LPA (spherical)"}


def main() -> None:
    log = TestLog("RO2_profiles", SO_LABEL)
    d = pd.read_parquet(PROCESSED_DIR / "SO2025_reframed.parquet").dropna(subset=IND).reset_index(drop=True)
    X = StandardScaler().fit_transform(d[IND].to_numpy(float))
    sweep, _ = select_n_levels(X, k_range=range(2, 7), covariance_types=COV, n_boot=50, min_class_prop=0.05, min_stability=0.75, seed=SEED)
    sweep["model"] = sweep["covariance_type"].map(NAME)
    sweep["admissible"] = (sweep["entropy_r2"] >= 0.80) & (sweep["stability_ari_mean"] >= 0.75) & (sweep["min_class_prop"] >= 0.05)
    save_table(sweep[["model", "k", "bic", "icl", "entropy_r2", "stability_ari_mean", "min_class_prop", "silhouette", "admissible"]], "RO2_model_sweep", SO_LABEL)
    if sweep["admissible"].any():
        ch, rule = sweep[sweep["admissible"]].sort_values("bic").iloc[0], "lowest BIC among admissible"
    else:
        ch, rule = sweep.sort_values("bic").iloc[0], "NO admissible solution; lowest BIC overall shown"
    k, cov = int(ch["k"]), str(ch["covariance_type"])
    prefs = pd.DataFrame([
        {"criterion": "BIC", "k": int(sweep.loc[sweep.bic.idxmin(), "k"]), "model": sweep.loc[sweep.bic.idxmin(), "model"]},
        {"criterion": "Entropy R2", "k": int(sweep.loc[sweep.entropy_r2.idxmax(), "k"]), "model": sweep.loc[sweep.entropy_r2.idxmax(), "model"]},
        {"criterion": "Bootstrap stability", "k": int(sweep.loc[sweep.stability_ari_mean.idxmax(), "k"]), "model": sweep.loc[sweep.stability_ari_mean.idxmax(), "model"]},
        {"criterion": "Frozen rule", "k": k, "model": NAME[cov]},
    ])
    save_table(prefs, "RO2_criteria_preferences", SO_LABEL)

    lab = _fit_gmm(X, k, cov, SEED, n_init=20).predict(X)
    d["profile_raw"] = lab
    order = d.groupby("profile_raw")[IND].mean().pipe(lambda m: (m - m.mean()) / m.std()).mean(axis=1).sort_values().index
    d["profile"] = d["profile_raw"].map({o: i + 1 for i, o in enumerate(order)})
    prof = d.groupby("profile").agg(n=("USE", "size"), USE=("USE", "mean"), SDLC=("SDLC", "mean"), AGENT=("AGENT", "mean"),
                                    TRUST=("TRUST", "mean"), SENT=("SENT", "mean"), gap=("gap", "mean"),
                                    JOBSAT=("JOBSAT", "mean"), IMP6_productivity=("IMP6", "mean"))
    prof["share"] = prof["n"] / prof["n"].sum()
    save_table(prof.reset_index(), "RO2_profile_means", SO_LABEL)
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
    km_row = {"k": k, "ARI_vs_selected": adjusted_rand_score(lab, km), "silhouette_kmeans": silhouette_score(X, km, sample_size=10000, random_state=SEED),
              "davies_bouldin_kmeans": davies_bouldin_score(X, km)}
    save_table(pd.DataFrame([km_row]), "RO2_kmeans_comparison", SO_LABEL)
    ext = []
    for v in ("JOBSAT", "IMP6", "gap"):
        g = [x[v].dropna().to_numpy() for _, x in d.groupby("profile")]
        h, p = kruskal(*g)
        ext.append({"variable": v, "kruskal_H": h, "p_value": p, "n": sum(len(x) for x in g)})
    save_table(pd.DataFrame(ext), "RO2_profile_external", SO_LABEL)

    log.add(objective="RO2", hypothesis="-", test="Sample (all 5 indicators)", estimate=len(d), status="descriptive")
    for _, r in prefs.iterrows():
        log.add(objective="RO2", hypothesis="H2", test=f"Preferred K: {r['criterion']}", estimate=r["k"], status="descriptive", notes=r["model"])
    log.add(objective="RO2", hypothesis="H2", test="Five adoption profiles (selected K = 5)", estimate=k, criterion="frozen rule selects K = 5",
            status="supported" if (k == 5 and sweep["admissible"].any()) else "not supported", n=len(d),
            notes=f"{NAME[cov]} K={k} ({rule}); entropy={ch['entropy_r2']:.3f}, ARI={ch['stability_ari_mean']:.3f}, smallest={ch['min_class_prop']:.1%}; "
                  f"criteria disagree: {prefs['k'].nunique() > 1}")
    log.add(objective="RO2", hypothesis="H2", test=f"k-means agreement at K={k}", estimate=km_row["ARI_vs_selected"], status="descriptive")
    for e in ext:
        log.add(objective="RO2", hypothesis="-", test=f"Profiles differ on {e['variable']} (Kruskal-Wallis)", estimate=e["kruskal_H"], p_value=e["p_value"],
                status="descriptive", n=e["n"])
    log.save()
    print(sweep[["model", "k", "bic", "entropy_r2", "stability_ari_mean", "min_class_prop", "admissible"]].round(3).to_string(index=False))
    print(prefs.to_string(index=False)); print(prof.round(3).to_string()); print(pd.DataFrame(ext).to_string(index=False)); print(km_row)


if __name__ == "__main__":
    main()
