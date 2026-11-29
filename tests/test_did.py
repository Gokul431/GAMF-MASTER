"""Unit tests for Algorithm 4: Staggered Difference-in-Differences & Parallel Pre-Trends."""

import numpy as np
import pandas as pd

from gamf.models.did import estimate_callaway_santanna_did


def test_staggered_did_recovers_known_treatment_effect_and_pretrends():
    rng = np.random.default_rng(42)
    n_repos = 80
    n_periods = 12
    true_att = -5.0

    cohorts = rng.choice([0, 5, 8], size=n_repos, p=[0.35, 0.35, 0.30])
    rows = []
    for i in range(n_repos):
        g = int(cohorts[i])
        unit_fe = rng.normal(30.0, 3.0)
        for t in range(1, n_periods + 1):
            time_fe = -0.3 * t
            treated = 1 if (g > 0 and t >= g) else 0
            y = unit_fe + time_fe + (true_att if treated else 0.0) + rng.normal(0.0, 0.6)
            rows.append({"repo_id": f"R{i}", "period": t, "cohort_g": g, "cycle_time": y})

    panel = pd.DataFrame(rows)
    res = estimate_callaway_santanna_did(panel, outcome_col="cycle_time")

    assert res["overall_ci_low"] <= true_att <= res["overall_ci_high"]
    assert abs(res["overall_att"] - true_att) < 0.6
    assert res["parallel_trends_supported"] is True
    assert res["pretrends_p_value"] > 0.05

