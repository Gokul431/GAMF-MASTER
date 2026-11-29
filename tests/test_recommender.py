"""Unit tests for Algorithm 5: Counterfactual Recommendation Engine."""

import numpy as np

from gamf.config import DIMENSIONS
from gamf.data.synthetic import generate_synthetic_survey
from gamf.models.clustering import fit_gmm_maturity_levels
from gamf.models.maturity_index import compute_hybrid_maturity_index
from gamf.models.mpi_net import train_mpi_net
from gamf.models.recommender import generate_counterfactual_recommendations


def test_counterfactual_recommendations_bounds_and_ranking():
    _, firm_df, _ = generate_synthetic_survey(n_firms=110, respondents_per_firm=2, save_outputs=False)
    scored_df, weights_meta = compute_hybrid_maturity_index(firm_df)
    clustered_df, _, _, cluster_bundle = fit_gmm_maturity_levels(scored_df, n_clusters=5, seed=42)

    mpi_deliv = train_mpi_net(clustered_df, "delivery_effectiveness", include_context=False, n_splits=5, seed=42)
    mpi_perf = train_mpi_net(clustered_df, "organizational_performance", include_context=False, n_splits=5, seed=42)

    low_profile = {d: 2.0 for d in DIMENSIONS}
    out = generate_counterfactual_recommendations(
        profile_7d=low_profile,
        mpi_delivery=mpi_deliv,
        mpi_performance=mpi_perf,
        cluster_bundle=cluster_bundle,
        weights_map=weights_meta["hybrid_multiplicative_weights"],
        max_effort_budget=1.5,
        top_k=6,
    )

    recs = out["recommendations"]
    assert len(recs) > 0
    assert (recs["effort_cost"] <= 1.5 + 1e-9).all()
    assert (recs["maturity_index_gain"] > 0).all()
    # Ranked descending by delta_performance
    assert np.all(np.diff(recs["delta_performance"].to_numpy()) <= 1e-9)

