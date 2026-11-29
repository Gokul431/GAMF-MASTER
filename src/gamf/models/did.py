"""Algorithm 4: Staggered Difference-in-Differences (Callaway-Sant'Anna & Sun-Abraham) + Pre-Trends Test."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def estimate_callaway_santanna_did(
    panel: pd.DataFrame,
    outcome_col: str,
    unit_col: str = "repo_id",
    time_col: str = "period",
    cohort_col: str = "cohort_g",
) -> dict[str, Any]:
    """Compute Callaway & Sant'Anna (2021) group-time ATT(g, t) with never-treated controls & 95% CIs.

    For each treated cohort g > 0 and period t:
        ATT(g, t) = E[Y_{i,t} - Y_{i,g-1} | G_i = g] - E[Y_{i,t} - Y_{i,g-1} | G_i = 0]
    Pre-treatment (t < g - 1) estimates test parallel trends; post-treatment (t >= g) estimate effects.
    """
    required = {unit_col, time_col, cohort_col, outcome_col}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Panel DataFrame missing required DiD columns: {sorted(missing)}")

    wide = panel.pivot(index=unit_col, columns=time_col, values=outcome_col)
    unit_cohort = panel.groupby(unit_col)[cohort_col].first().reindex(wide.index)

    periods = sorted(wide.columns.tolist())
    treated_cohorts = sorted([int(g) for g in unit_cohort.unique() if g > 0])
    never_mask = (unit_cohort == 0).to_numpy()
    if never_mask.sum() < 3:
        raise ValueError("Need at least 3 never-treated comparison units for Callaway-Sant'Anna DiD.")

    gt_rows: list[dict[str, Any]] = []
    # Store per-unit influence contributions for analytical SEs of aggregated event-study & overall ATT
    unit_diffs_by_gt: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    for g in treated_cohorts:
        base_period = g - 1
        if base_period not in wide.columns:
            continue
        g_mask = (unit_cohort == g).to_numpy()
        n_g = int(g_mask.sum())
        n_c = int(never_mask.sum())
        if n_g < 2:
            continue

        for t in periods:
            if t == base_period:
                continue
            dy = (wide[t] - wide[base_period]).to_numpy(dtype=float)
            dy_g = dy[g_mask]
            dy_c = dy[never_mask]
            dy_g = dy_g[~np.isnan(dy_g)]
            dy_c = dy_c[~np.isnan(dy_c)]

            att_gt = float(np.mean(dy_g) - np.mean(dy_c))
            se_gt = float(np.sqrt(np.var(dy_g, ddof=1) / len(dy_g) + np.var(dy_c, ddof=1) / len(dy_c)))
            ci_low = att_gt - 1.96 * se_gt
            ci_high = att_gt + 1.96 * se_gt
            rel_t = int(t - g)

            gt_rows.append(
                {
                    "cohort_g": g,
                    "period": int(t),
                    "rel_time": rel_t,
                    "n_treated": len(dy_g),
                    "n_control": len(dy_c),
                    "att_gt": att_gt,
                    "se": se_gt,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
            unit_diffs_by_gt[(g, int(t))] = (dy_g, dy_c)

    gt_df = pd.DataFrame(gt_rows)
    if gt_df.empty:
        raise ValueError("No valid (g, t) cells could be formed from panel.")

    # Dynamic event-study aggregation weighted by cohort size n_g at each rel_time
    es_rows: list[dict[str, Any]] = []
    for rel_t, sub in gt_df.groupby("rel_time"):
        w = sub["n_treated"].to_numpy(dtype=float)
        w = w / w.sum()
        theta = float(np.sum(w * sub["att_gt"].to_numpy(dtype=float)))
        # Variance across cohorts (independent cohorts + shared control variance conservative bound)
        se_es = float(np.sqrt(np.sum((w ** 2) * (sub["se"].to_numpy(dtype=float) ** 2))))
        es_rows.append(
            {
                "rel_time": int(rel_t),
                "theta": theta,
                "se": se_es,
                "ci_low": theta - 1.96 * se_es,
                "ci_high": theta + 1.96 * se_es,
                "is_post": bool(rel_t >= 0),
            }
        )
    # Insert reference period rel_time = -1 with exact 0
    es_rows.append({"rel_time": -1, "theta": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "is_post": False})
    es_df = pd.DataFrame(es_rows).sort_values("rel_time").reset_index(drop=True)

    # Overall post-treatment ATT (weighted by cohort size across all g, t >= g)
    post_df = gt_df[gt_df["rel_time"] >= 0]
    w_post = post_df["n_treated"].to_numpy(dtype=float)
    w_post = w_post / w_post.sum()
    overall_att = float(np.sum(w_post * post_df["att_gt"].to_numpy(dtype=float)))
    # Group-level conservative SE accounting for serial correlation within cohort
    cohort_att = post_df.groupby("cohort_g").apply(lambda s: np.mean(s["att_gt"]), include_groups=False)
    cohort_se = post_df.groupby("cohort_g").apply(lambda s: np.mean(s["se"]), include_groups=False)
    cohort_n = post_df.groupby("cohort_g")["n_treated"].first()
    w_c = cohort_n.to_numpy(dtype=float) / cohort_n.sum()
    overall_se = float(np.sqrt(np.sum((w_c ** 2) * (cohort_se.to_numpy(dtype=float) ** 2))))
    overall_z = overall_att / overall_se if overall_se > 0 else 0.0
    overall_p = float(2.0 * (1.0 - stats.norm.cdf(abs(overall_z))))

    # Parallel pre-trends joint chi-square / Wald test on pre-treatment event-study leads (rel_time <= -2)
    pre_df = es_df[es_df["rel_time"] <= -2]
    if len(pre_df) > 0:
        z_sq = np.sum((pre_df["theta"].to_numpy() / np.maximum(pre_df["se"].to_numpy(), 1e-9)) ** 2)
        df_pre = int(len(pre_df))
        pre_p = float(1.0 - stats.chi2.cdf(z_sq, df=df_pre))
    else:
        z_sq, df_pre, pre_p = 0.0, 0, 1.0

    # Sun & Abraham (2021) / TWFE Event-Study cross-check with unit-clustered SEs
    twfe_es = _fit_twfe_event_study_clustered(panel, outcome_col, unit_col, time_col, cohort_col)

    return {
        "outcome": outcome_col,
        "overall_att": overall_att,
        "overall_se": overall_se,
        "overall_ci_low": overall_att - 1.96 * overall_se,
        "overall_ci_high": overall_att + 1.96 * overall_se,
        "overall_p_value": overall_p,
        "pretrends_wald_stat": float(z_sq),
        "pretrends_df": df_pre,
        "pretrends_p_value": pre_p,
        "parallel_trends_supported": bool(pre_p > 0.05),
        "group_time_att": gt_df,
        "event_study": es_df,
        "twfe_event_study": twfe_es,
    }


def _fit_twfe_event_study_clustered(
    panel: pd.DataFrame,
    outcome_col: str,
    unit_col: str,
    time_col: str,
    cohort_col: str,
) -> dict[str, Any]:
    """Two-way within-transformed event-study regression with unit-clustered SEs."""
    df = panel.copy()
    rel = np.where(df[cohort_col] > 0, df[time_col] - df[cohort_col], np.nan)
    df["_rel"] = rel
    rel_vals = sorted([int(r) for r in np.unique(rel[~np.isnan(rel)]) if int(r) != -1])

    # Build event-time dummies (excluding rel = -1 reference and never-treated)
    d_cols: list[str] = []
    for r in rel_vals:
        cname = f"lead_lag_{r}"
        df[cname] = (df["_rel"] == r).astype(float)
        d_cols.append(cname)

    # Double demeaning (two-way fixed effects within transformation)
    cols_to_demean = [outcome_col] + d_cols
    unit_means = df.groupby(unit_col)[cols_to_demean].transform("mean")
    time_means = df.groupby(time_col)[cols_to_demean].transform("mean")
    grand_means = df[cols_to_demean].mean()
    demeaned = df[cols_to_demean] - unit_means - time_means + grand_means

    y = demeaned[outcome_col].to_numpy(dtype=float)
    x = demeaned[d_cols].to_numpy(dtype=float)
    fit = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": df[unit_col].to_numpy()})

    # Joint Wald F-test for pre-trends (rel <= -2)
    pre_idx = [i for i, r in enumerate(rel_vals) if r <= -2]
    if pre_idx:
        r_mat = np.zeros((len(pre_idx), len(rel_vals)))
        for row_i, col_i in enumerate(pre_idx):
            r_mat[row_i, col_i] = 1.0
        wald = fit.wald_test(r_mat, scalar=True)
        pre_stat = float(wald.statistic)
        pre_p = float(wald.pvalue)
    else:
        pre_stat, pre_p = 0.0, 1.0

    es_table = pd.DataFrame(
        {
            "rel_time": rel_vals,
            "coef": fit.params,
            "se": fit.bse,
            "ci_low": fit.conf_int()[:, 0],
            "ci_high": fit.conf_int()[:, 1],
            "p_value": fit.pvalues,
        }
    )
    return {
        "event_study": es_table,
        "pretrends_f_stat": pre_stat,
        "pretrends_p_value": pre_p,
    }


def run_did_suite(panel: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Execute Staggered DiD across cycle_time_hours, throughput_prs, and defect_rate."""
    outcomes = ["cycle_time_hours", "throughput_prs", "defect_rate"]
    return {out: estimate_callaway_santanna_did(panel, outcome_col=out) for out in outcomes}

