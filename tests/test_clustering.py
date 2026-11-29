"""Unit tests for Algorithm 2: maturity level learning, K selection and level validation."""

import numpy as np
import pandas as pd
import pytest

from gamf.config import DIMENSIONS
from gamf.data.synthetic import generate_synthetic_survey
from gamf.models.clustering import (
    fit_gmm_maturity_levels,
    index_band_agreement,
    level_labels_for_k,
    select_n_levels,
    validate_level_ordering,
)
from gamf.models.maturity_index import compute_hybrid_maturity_index


@pytest.fixture(scope="module")
def scored():
    _, firm_df, _ = generate_synthetic_survey(n_firms=120, respondents_per_firm=2, save_outputs=False)
    scored_df, meta = compute_hybrid_maturity_index(firm_df)
    weights = np.array([meta["hybrid_multiplicative_weights"][d] for d in DIMENSIONS])
    return scored_df, weights


def test_index_levels_monotonic_and_metrics_valid(scored):
    scored_df, weights = scored
    clustered_df, comp_df, sweep_df, bundle = fit_gmm_maturity_levels(
        scored_df, n_clusters=5, seed=42, index_weights=weights, n_boot=5
    )
    assert bundle.feature_space == "index"
    assert bundle.n_levels == 5
    assert bundle.selection["k_source"] == "theory-driven (fixed)"
    assert len(comp_df) == 4  # primary index GMM, profile GMM, LPA, K-Means
    assert comp_df["silhouette_profile"].between(-1, 1).all()
    assert (comp_df["davies_bouldin_profile"] >= 0).all()
    assert "ari_vs_true_strata" in comp_df.columns  # synthetic data carries planted strata
    assert set(sweep_df["k"]) == set(range(2, 8))

    means = clustered_df.groupby("maturity_level")["hybrid_maturity_index"].mean().sort_index()
    assert len(means) == 5
    assert np.all(np.diff(means.to_numpy()) > 0)

    # Prediction needs only D1..D7 (as in the dashboard and recommender)
    levels, probs, labels = bundle.predict_levels(scored_df[list(DIMENSIONS)].iloc[:5])
    assert len(levels) == 5 and probs.shape == (5, 5)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert all(lbl.startswith("Level ") for lbl in labels)


def test_auto_k_uses_recommendation(scored):
    scored_df, weights = scored
    clustered_df, _, _, bundle = fit_gmm_maturity_levels(
        scored_df, n_clusters="auto", index_weights=weights, n_boot=5
    )
    sel = bundle.selection
    assert sel["k_source"] == "data-driven"
    assert sel["used_k"] == sel["recommended_k"] == bundle.n_levels
    assert clustered_df["maturity_level"].nunique() == bundle.n_levels
    assert {f"prob_level_{i}" for i in range(1, bundle.n_levels + 1)} <= set(clustered_df.columns)


def test_profile_feature_space_still_supported(scored):
    scored_df, _ = scored
    clustered_df, comp_df, _, bundle = fit_gmm_maturity_levels(
        scored_df, n_clusters=4, feature_space="profile", n_boot=3
    )
    assert bundle.scaler is not None and bundle.n_levels == 4
    assert len(comp_df) == 3
    means = clustered_df.groupby("maturity_level")["hybrid_maturity_index"].mean().sort_index()
    assert np.all(np.diff(means.to_numpy()) > 0)


def test_select_n_levels_finds_clear_three_group_structure():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(m, 0.15, 80) for m in (1.0, 3.0, 5.0)]).reshape(-1, 1)
    sweep, sel = select_n_levels(x, k_range=range(2, 6), n_boot=5)
    assert sel["recommended_k"] == 3
    assert sweep.loc[sweep["k"] == 3, "stability_ari_mean"].iloc[0] > 0.9


def test_level_labels_for_k():
    assert level_labels_for_k(5)[5] == "Level 5: Transformative"
    three = level_labels_for_k(3)
    assert list(three) == [1, 2, 3] and three[1].endswith("Exploring") and three[3].endswith("Transformative")
    assert len(set(level_labels_for_k(7).values())) == 7


def test_validate_level_ordering_and_band_agreement():
    rng = np.random.default_rng(3)
    lvl = np.repeat([1, 2, 3], 40)
    df = pd.DataFrame({d: lvl + rng.normal(0, 0.3, 120) for d in DIMENSIONS})
    df["maturity_level"] = lvl
    summary, pairs = validate_level_ordering(df)
    assert len(summary) == 7 and summary["means_monotonic"].all()
    assert (summary["adjacent_pairs_significant"] == 2).all()
    assert pairs["p_holm"].ge(pairs["p_raw"]).all()

    kappa = index_band_agreement(lvl, (lvl - 1) * 33.3 + 10, k=3)
    assert kappa == pytest.approx(1.0)
