"""Unit tests for Algorithm 1: Fuzzy AHP, Entropy Weight Method, and Hybrid Maturity Index."""

import numpy as np
import pandas as pd
import pytest

from gamf.config import DIMENSIONS
from gamf.models.maturity_index import (
    compute_entropy_weights,
    compute_fuzzy_ahp_weights,
    compute_hybrid_maturity_index,
    compute_hybrid_weights,
)


def test_fuzzy_ahp_weights_consistent_and_normalized():
    res = compute_fuzzy_ahp_weights()
    assert res.is_consistent is True
    assert res.cr < 0.10
    assert len(res.weights) == 7
    assert np.isclose(res.weights.sum(), 1.0)
    assert np.all(res.weights > 0)


def test_fuzzy_ahp_rejects_inconsistent_matrix():
    # Construct deliberately intransitive pairwise matrix (A>B=9, B>C=9, C>A=9)
    bad = np.array([
        [1.0, 9.0, 1.0 / 9.0],
        [1.0 / 9.0, 1.0, 9.0],
        [9.0, 1.0 / 9.0, 1.0],
    ])
    with pytest.raises(ValueError, match="consistency"):
        compute_fuzzy_ahp_weights(crisp_matrix=bad, dimension_codes=["D1", "D2", "D3"])


def test_entropy_weights_zero_log_zero_and_normalization():
    df = pd.DataFrame({
        "D1": [1.0, 5.0, 1.0, 5.0],
        "D2": [3.0, 3.0, 3.0, 3.0],  # zero variance -> zero divergence
        "D3": [1.0, 2.0, 4.0, 5.0],
    })
    ewm = compute_entropy_weights(df, dimension_codes=["D1", "D2", "D3"])
    assert np.isclose(ewm["weights"].sum(), 1.0)
    assert ewm["weights"][1] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.isfinite(ewm["entropy"]))


def test_hybrid_maturity_index_bounds():
    df = pd.DataFrame({d: [1.0, 3.0, 5.0] for d in DIMENSIONS})
    scored, meta = compute_hybrid_maturity_index(df)
    assert scored["hybrid_maturity_index"].iloc[0] == pytest.approx(1.0)
    assert scored["hybrid_maturity_index"].iloc[2] == pytest.approx(5.0)
    assert scored["hybrid_maturity_index_100"].iloc[0] == pytest.approx(0.0)
    assert scored["hybrid_maturity_index_100"].iloc[2] == pytest.approx(100.0)
    w_conv = compute_hybrid_weights(
        np.array(list(meta["fuzzy_ahp"]["weights"].values())),
        np.array(list(meta["entropy_ewm"]["weights"].values())),
        alpha=0.5,
        method="convex",
    )
    assert np.isclose(w_conv.sum(), 1.0)


# ---------------------------------------------------------------------------
# Expert panel aggregation (Fuzzy AHP with several experts)
# ---------------------------------------------------------------------------
from gamf.models.maturity_index import (  # noqa: E402
    AHP_SOURCE_EXPERT_PANEL,
    AHP_SOURCE_EQUAL_WEIGHTS,
    DEFAULT_SAATY_CRISP_MATRIX,
    aggregate_expert_panel,
    build_pairwise_form,
    judgments_to_matrices,
    kendall_w,
    saaty_consistency,
)

CODES = list(DIMENSIONS.keys())


def _fill_form_from_priorities(expert_id: str, priorities: list[float]) -> pd.DataFrame:
    """Fill a pairwise form the way a reasonably consistent expert would (integer Saaty intensities)."""
    form = build_pairwise_form([expert_id])
    p = dict(zip(CODES, priorities))
    for i, row in form.iterrows():
        ratio = p[row.dim_a] / p[row.dim_b]
        intensity = int(np.clip(round(max(ratio, 1.0 / ratio)), 1, 9))
        form.at[i, "intensity"] = intensity
        form.at[i, "more_important"] = "equal" if intensity == 1 else (row.dim_a if ratio > 1 else row.dim_b)
    return form


def _intransitive_form(expert_id: str) -> pd.DataFrame:
    form = build_pairwise_form([expert_id])
    form["more_important"] = "equal"
    form["intensity"] = 1
    cycle = {("D1", "D2"): ("D1", 9), ("D2", "D3"): ("D2", 9), ("D1", "D3"): ("D3", 9)}
    for i, row in form.iterrows():
        if (row.dim_a, row.dim_b) in cycle:
            form.at[i, "more_important"], form.at[i, "intensity"] = cycle[(row.dim_a, row.dim_b)]
    return form


def test_pairwise_form_has_all_pairs():
    form = build_pairwise_form(["E01", "E02"])
    assert len(form) == 2 * 21
    assert set(form["dim_a"]) | set(form["dim_b"]) == set(CODES)


def test_judgments_to_matrices_reciprocal_and_validated():
    form = _fill_form_from_priorities("E01", [5, 4, 3, 3, 4, 2, 1])
    mat = judgments_to_matrices(form)["E01"]
    assert np.allclose(mat * mat.T, 1.0)
    assert np.allclose(np.diag(mat), 1.0)

    with pytest.raises(ValueError, match="pairs"):
        judgments_to_matrices(form.iloc[:-1])
    bad = form.copy()
    bad.loc[0, "intensity"] = 12
    with pytest.raises(ValueError, match="1-9"):
        judgments_to_matrices(bad)


def test_expert_panel_excludes_inconsistent_expert():
    form = pd.concat(
        [
            _fill_form_from_priorities("E01", [5, 4, 3, 3, 4, 2, 1]),
            _fill_form_from_priorities("E02", [4, 4, 3, 2, 5, 2, 1]),
            _fill_form_from_priorities("E03", [5, 3, 3, 2, 4, 3, 1]),
            _intransitive_form("E04"),
        ]
    )
    panel = aggregate_expert_panel(judgments_to_matrices(form))
    assert panel.excluded_experts == ["E04"]
    assert panel.included_experts == ["E01", "E02", "E03"]
    assert panel.ahp.cr < 0.10
    assert np.isclose(panel.ahp.weights.sum(), 1.0)
    # Aggregated TFN matrix keeps fuzzy reciprocity: a_ji = (1/u_ij, 1/m_ij, 1/l_ij)
    tfn = panel.aggregated_tfn
    assert np.allclose(tfn[:, :, 0] * np.transpose(tfn[:, :, 2]), 1.0)
    assert np.allclose(tfn[:, :, 1] * np.transpose(tfn[:, :, 1]), 1.0)
    # Experts largely agree on ranking -> high concordance; least important dimension D7 gets lowest weight
    assert panel.kendall_w > 0.7
    assert int(np.argmin(panel.ahp.weights)) == CODES.index("D7")


def test_expert_panel_fails_when_no_expert_consistent():
    with pytest.raises(ValueError, match="consistency"):
        aggregate_expert_panel(judgments_to_matrices(_intransitive_form("E09")))


def test_kendall_w_extremes():
    w_full, _, p_full = kendall_w(np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]))
    w_none, _, _ = kendall_w(np.array([[1, 2, 3, 4], [4, 3, 2, 1]]))
    assert w_full == pytest.approx(1.0)
    assert w_none == pytest.approx(0.0)
    assert p_full < 0.05


def test_saaty_consistency_of_default_is_zero():
    _, _, cr = saaty_consistency(DEFAULT_SAATY_CRISP_MATRIX)
    assert cr == pytest.approx(0.0, abs=1e-9)


def test_hybrid_index_records_ahp_source():
    df = pd.DataFrame({d: [1.0, 2.5, 3.0, 4.5] for d in DIMENSIONS})
    df["D3"] = [2.0, 2.0, 4.0, 5.0]
    _, meta_default = compute_hybrid_maturity_index(df)
    assert meta_default["ahp_source"] == AHP_SOURCE_EQUAL_WEIGHTS

    panel = aggregate_expert_panel(
        judgments_to_matrices(
            pd.concat(
                [
                    _fill_form_from_priorities("E01", [5, 4, 3, 3, 4, 2, 1]),
                    _fill_form_from_priorities("E02", [4, 4, 3, 2, 5, 2, 1]),
                ]
            )
        )
    )
    _, meta_panel = compute_hybrid_maturity_index(df, expert_panel=panel)
    assert meta_panel["ahp_source"] == AHP_SOURCE_EXPERT_PANEL
    assert meta_panel["expert_panel"]["n_experts"] == 2
    assert np.isclose(sum(meta_panel["fuzzy_ahp"]["weights"].values()), 1.0)


# ---------------------------------------------------------------------------
# Index robustness suite
# ---------------------------------------------------------------------------
def test_index_robustness_suite_outputs_valid():
    from gamf.models.index_robustness import run_index_robustness_suite

    rng = np.random.default_rng(0)
    base = rng.uniform(1.5, 4.5, size=80)
    df = pd.DataFrame({d: np.clip(base + rng.normal(0, 0.4, 80), 1, 5) for d in DIMENSIONS})
    df["delivery_effectiveness"] = base + rng.normal(0, 0.3, 80)
    scored, meta = compute_hybrid_maturity_index(df)

    res = run_index_robustness_suite(scored, meta, crisp_matrix=DEFAULT_SAATY_CRISP_MATRIX, n_boot=50, n_sim=100)

    schemes = res["scheme_comparison"].set_index("scheme")
    assert schemes.loc["Hybrid multiplicative", "spearman_rho"] == pytest.approx(1.0)
    assert schemes.loc["Hybrid multiplicative", "max_rank_shift"] == 0.0

    boot = res["entropy_bootstrap"]
    assert ((boot["ci_low"] <= boot["ewm_weight"]) & (boot["ewm_weight"] <= boot["ci_high"])).all()
    assert boot["rank_stability"].between(0, 1).all()

    pert = res["weight_perturbation"]
    assert -1.0 <= pert["spearman_p05"] <= pert["spearman_median"] <= 1.0
    assert 0.0 <= pert["share_firms_changing_quintile_mean"] <= 1.0

    fz = res["fuzziness_sensitivity"]
    assert np.allclose(fz[CODES].sum(axis=1), 1.0)
    assert set(res["criterion_validity"]["outcome"]) == {"delivery_effectiveness"}

