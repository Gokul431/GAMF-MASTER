"""Parameter-recovery simulation for Algorithm 2 (maturity level learning).

The synthetic generator plants K_true = 5 latent maturity strata. Re-running the level-learning
procedure on many simulated samples answers two methodological questions:

    1. Which feature space / model recovers the planted levels best? (adjusted Rand index vs truth)
    2. How many firms are needed before BIC-based selection recovers K_true on its own?

Results justify the modelling choices and give a sample-size target for the real survey.
They describe the method, not real organizations.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from gamf.config import DIMENSIONS
from gamf.data.synthetic import generate_synthetic_survey
from gamf.models.clustering import _fit_gmm, select_n_levels
from gamf.models.maturity_index import compute_hybrid_maturity_index


def run_level_recovery_simulation(
    n_firms_grid: Iterable[int] = (150, 300, 600),
    seeds: Iterable[int] = range(5),
    k_true: int = 5,
    n_boot: int = 10,
) -> pd.DataFrame:
    """One row per (n_firms, seed): selected K per criterion and ARI vs planted strata at K_true."""
    rows = []
    for n_firms in n_firms_grid:
        for seed in seeds:
            _, firm_df, _ = generate_synthetic_survey(n_firms=n_firms, seed=int(seed), save_outputs=False)
            scored, _ = compute_hybrid_maturity_index(firm_df)
            truth = scored["true_latent_stratum"].to_numpy()
            x_index = scored[["hybrid_maturity_index"]].to_numpy(dtype=float)
            x_profile = StandardScaler().fit_transform(scored[list(DIMENSIONS)].to_numpy(dtype=float))

            _, sel_index = select_n_levels(x_index, covariance_types=("tied",), n_boot=n_boot, seed=int(seed))
            _, sel_profile = select_n_levels(
                x_profile, covariance_types=("diag", "spherical", "tied"), n_boot=n_boot, seed=int(seed)
            )
            rows.append(
                {
                    "n_firms": n_firms,
                    "seed": int(seed),
                    "index_bic_k": sel_index["bic_min_k"],
                    "index_recommended_k": sel_index["recommended_k"],
                    "profile_bic_k": sel_profile["bic_min_k"],
                    "profile_recommended_k": sel_profile["recommended_k"],
                    "ari_index_gmm_tied": adjusted_rand_score(truth, _fit_gmm(x_index, k_true, "tied", int(seed)).predict(x_index)),
                    "ari_profile_gmm_tied": adjusted_rand_score(truth, _fit_gmm(x_profile, k_true, "tied", int(seed)).predict(x_profile)),
                    "ari_profile_lpa_diag": adjusted_rand_score(truth, _fit_gmm(x_profile, k_true, "diag", int(seed)).predict(x_profile)),
                    "ari_profile_kmeans": adjusted_rand_score(
                        truth, KMeans(n_clusters=k_true, n_init=20, random_state=int(seed)).fit_predict(x_profile)
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_level_recovery(sim_df: pd.DataFrame, k_true: int = 5) -> pd.DataFrame:
    """Per sample size: share of runs selecting K_true, mean selected K, and mean ARI per model."""
    ari_cols = [c for c in sim_df.columns if c.startswith("ari_")]
    k_cols = ["index_bic_k", "index_recommended_k", "profile_bic_k", "profile_recommended_k"]
    agg: dict[str, tuple[str, object]] = {}
    for c in k_cols:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_hit_rate"] = (c, lambda s, k=k_true: float(np.mean(np.asarray(s) == k)))
    for c in ari_cols:
        agg[f"{c}_mean"] = (c, "mean")
    return sim_df.groupby("n_firms").agg(**agg).reset_index()
