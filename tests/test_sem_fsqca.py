"""Unit tests for Phase 7: Psychometrics, PLS-SEM (bootstrap), and fsQCA."""

import numpy as np

from gamf.data.synthetic import generate_synthetic_survey
from gamf.models.sem_fsqca import (
    calibrate_fuzzy_logistic,
    compute_measurement_model,
    cronbach_alpha,
    run_fsqca,
    run_pls_sem_bootstrap,
)


def test_psychometrics_and_pls_sem_bootstrap():
    resp_df, _, _ = generate_synthetic_survey(n_firms=150, respondents_per_firm=4, save_outputs=False)
    meas = compute_measurement_model(resp_df)
    rel = meas["reliability_table"]

    assert ((rel["cronbach_alpha"] >= 0.0) & (rel["cronbach_alpha"] <= 1.0)).all()
    assert ((rel["ave"] > 0.4) & (rel["ave"] <= 1.0)).all()
    assert meas["harman_single_factor_pct"] < 80.0
    assert cronbach_alpha(resp_df, ["Q07", "Q08", "Q09", "Q10"]) > 0.7

    sem = run_pls_sem_bootstrap(resp_df, n_bootstrap=200, seed=42)
    paths = sem["structural_paths"].set_index("path")
    assert paths.loc["Maturity -> Delivery (a)", "beta"] > 0.3
    assert paths.loc["Delivery -> Performance (b)", "beta"] > 0.1
    assert bool(paths.loc["Delivery -> Performance (b)", "significant_95"]) is True
    assert 0.0 < sem["mediation_vaf"] <= 1.0


def test_fsqca_calibration_and_minimization():
    _, firm_df, _ = generate_synthetic_survey(n_firms=120, respondents_per_firm=2, save_outputs=False)
    cal = calibrate_fuzzy_logistic(firm_df["D1"])
    assert (cal >= 0.0).all() and (cal <= 1.0).all()

    res = run_fsqca(firm_df, freq_threshold=2, consistency_threshold=0.75, pri_threshold=0.55)
    assert not res["necessity_table"].empty
    assert not res["truth_table"].empty
    assert not res["solutions_table"].empty
    assert res["complex_solution_consistency"] >= 0.70

