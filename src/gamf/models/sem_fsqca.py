"""Phase 7: Psychometrics, PLS-SEM (5,000-sample Bootstrap, Mediation, Moderation) & fsQCA."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from gamf.config import (
    DELIVERY_EFFECTIVENESS_ITEMS,
    DIMENSIONS,
    ORG_PERFORMANCE_ITEMS,
    RANDOM_SEED,
)

CONSTRUCT_ITEMS: dict[str, list[str]] = {
    **DIMENSIONS,
    "DELIV": DELIVERY_EFFECTIVENESS_ITEMS,
    "PERF": ORG_PERFORMANCE_ITEMS,
}


def cronbach_alpha(df: pd.DataFrame, items: list[str]) -> float:
    """Compute Cronbach's Alpha for internal consistency reliability."""
    sub = df[items].dropna().to_numpy(dtype=float)
    k = sub.shape[1]
    if k < 2 or sub.shape[0] < 3:
        return float("nan")
    item_vars = sub.var(axis=0, ddof=1)
    total_var = sub.sum(axis=1).var(ddof=1)
    if np.isclose(total_var, 0.0):
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def _first_pc_loadings(sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract standardized reflective latent score & outer loadings via 1st principal component (PLS Mode A)."""
    z = (sub - sub.mean(axis=0)) / np.where(sub.std(axis=0, ddof=1) > 0, sub.std(axis=0, ddof=1), 1.0)
    cov = np.cov(z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    w = eigvecs[:, -1]
    # Align sign so majority of weights are positive
    if np.sum(w) < 0:
        w = -w
    score = z @ w
    score_std = score.std(ddof=1)
    score = score / (score_std if score_std > 0 else 1.0)
    loadings = np.array([np.corrcoef(z[:, j], score)[0, 1] for j in range(z.shape[1])], dtype=float)
    return score, loadings


def compute_measurement_model(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Cronbach's Alpha, Composite Reliability (CR), AVE, Fornell-Larcker, HTMT, and Harman's test."""
    constructs = list(CONSTRUCT_ITEMS.keys())
    latent_scores = pd.DataFrame(index=df.index)
    reliability_rows: list[dict[str, Any]] = []
    all_items: list[str] = []

    for cname, items in CONSTRUCT_ITEMS.items():
        all_items.extend(items)
        sub = df[items].dropna().to_numpy(dtype=float)
        score, loadings = _first_pc_loadings(sub)
        latent_scores.loc[df[items].dropna().index, cname] = score

        lam_sq = loadings ** 2
        ave = float(np.mean(lam_sq))
        sum_lam = float(np.sum(loadings))
        sum_err = float(np.sum(1.0 - lam_sq))
        cr = float((sum_lam ** 2) / ((sum_lam ** 2) + sum_err)) if (sum_lam ** 2 + sum_err) > 0 else 0.0
        alpha = cronbach_alpha(df, items)

        reliability_rows.append(
            {
                "construct": cname,
                "n_items": len(items),
                "cronbach_alpha": round(alpha, 4),
                "composite_reliability": round(cr, 4),
                "ave": round(ave, 4),
                "min_loading": round(float(np.min(loadings)), 4),
                "mean_loading": round(float(np.mean(loadings)), 4),
            }
        )

    reliability_df = pd.DataFrame(reliability_rows)

    # Fornell-Larcker Criterion Matrix (diagonal = sqrt(AVE), off-diagonal = construct correlations)
    corr_mat = latent_scores[constructs].corr()
    fl_mat = corr_mat.copy()
    fl_passed = True
    for i, c in enumerate(constructs):
        sqrt_ave = float(np.sqrt(reliability_df.loc[reliability_df["construct"] == c, "ave"].iloc[0]))
        fl_mat.iloc[i, i] = sqrt_ave
        max_off = float(np.max(np.abs(corr_mat.iloc[i, :].drop(c).to_numpy())))
        if sqrt_ave <= max_off:
            fl_passed = False

    # HTMT (Heterotrait-Monotrait Ratio) Matrix on standardized items
    z_all = df[all_items].dropna()
    z_all = (z_all - z_all.mean()) / z_all.std(ddof=1)
    item_corr = z_all.corr().abs()

    htmt_mat = pd.DataFrame(np.nan, index=constructs, columns=constructs)
    max_htmt = 0.0
    for i, c1 in enumerate(constructs):
        items1 = CONSTRUCT_ITEMS[c1]
        mono1_vals = item_corr.loc[items1, items1].to_numpy()
        mono1 = float(np.mean(mono1_vals[np.triu_indices(len(items1), k=1)]))
        for j in range(i + 1, len(constructs)):
            c2 = constructs[j]
            items2 = CONSTRUCT_ITEMS[c2]
            mono2_vals = item_corr.loc[items2, items2].to_numpy()
            mono2 = float(np.mean(mono2_vals[np.triu_indices(len(items2), k=1)]))
            hetero = float(item_corr.loc[items1, items2].to_numpy().mean())
            denom = float(np.sqrt(max(mono1 * mono2, 1e-9)))
            val = hetero / denom
            htmt_mat.loc[c1, c2] = val
            htmt_mat.loc[c2, c1] = val
            max_htmt = max(max_htmt, val)

    # Harman's Single-Factor Test (unrotated PCA first eigenvalue proportion < 0.50)
    eigvals = np.linalg.eigvalsh(item_corr.to_numpy())
    harman_var_pct = float(np.max(eigvals) / len(all_items) * 100.0)

    return {
        "reliability_table": reliability_df,
        "latent_scores": latent_scores,
        "fornell_larcker": fl_mat,
        "fornell_larcker_passed": fl_passed,
        "htmt_matrix": htmt_mat,
        "max_htmt": round(max_htmt, 4),
        "htmt_passed_085": bool(max_htmt < 0.85),
        "htmt_passed_090": bool(max_htmt < 0.90),
        "harman_single_factor_pct": round(harman_var_pct, 2),
        "harman_passed": bool(harman_var_pct < 50.0),
    }


def _ols_path(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Fast standardized OLS path coefficients (with intercept) + R^2 for bootstrap loop."""
    x_design = np.column_stack([np.ones(len(x)), x])
    beta, _, _, _ = np.linalg.lstsq(x_design, y, rcond=None)
    y_hat = x_design @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return beta[1:], r2


def run_pls_sem_bootstrap(
    df: pd.DataFrame,
    n_bootstrap: int = 5000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Estimate structural model (Maturity -> Delivery -> Performance, plus D6 moderation) with 5,000 bootstraps."""
    meas = compute_measurement_model(df)
    scores = meas["latent_scores"].dropna().copy()

    # Second-order standardized GAMF Maturity latent score across D1..D7
    dims = list(DIMENSIONS.keys())
    m_raw = scores[dims].mean(axis=1).to_numpy()
    m_std = (m_raw - m_raw.mean()) / m_raw.std(ddof=1)
    d6_std = (scores["D6"].to_numpy() - scores["D6"].mean()) / scores["D6"].std(ddof=1)
    deliv_std = (scores["DELIV"].to_numpy() - scores["DELIV"].mean()) / scores["DELIV"].std(ddof=1)
    perf_std = (scores["PERF"].to_numpy() - scores["PERF"].mean()) / scores["PERF"].std(ddof=1)
    mod_term = m_std * d6_std

    # Point estimates:
    # Eq 1 (Mediation + Moderation): DELIV ~ a*Maturity + g*D6 + mod*(Maturity*D6)
    x1 = np.column_stack([m_std, d6_std, mod_term])
    b1, r2_deliv = _ols_path(x1, deliv_std)
    a_path, gov_path, mod_path = float(b1[0]), float(b1[1]), float(b1[2])

    # Eq 2 (Outcome): PERF ~ c_prime*Maturity + b*DELIV
    x2 = np.column_stack([m_std, deliv_std])
    b2, r2_perf = _ols_path(x2, perf_std)
    c_prime_path, b_path = float(b2[0]), float(b2[1])
    indirect_ab = a_path * b_path
    total_effect = indirect_ab + c_prime_path
    vaf = indirect_ab / total_effect if not np.isclose(total_effect, 0.0) else 0.0

    # Eq 3 (Dimension-level -> DELIV)
    x_dims = scores[dims].to_numpy(dtype=float)
    b_dims, r2_dims = _ols_path(x_dims, deliv_std)

    # Stone-Geisser Q^2 via 7-fold blindfolding cross-validation on Eq 1 and Eq 2
    n = len(m_std)
    folds = np.arange(n) % 7
    sse_deliv, sso_deliv = 0.0, float(np.sum((deliv_std - deliv_std.mean()) ** 2))
    sse_perf, sso_perf = 0.0, float(np.sum((perf_std - perf_std.mean()) ** 2))
    for f in range(7):
        tr, te = folds != f, folds == f
        beta1_f, _ = _ols_path(x1[tr], deliv_std[tr])
        pred1 = (x1[te] @ beta1_f) + (deliv_std[tr].mean() - (x1[tr].mean(axis=0) @ beta1_f))
        sse_deliv += float(np.sum((deliv_std[te] - pred1) ** 2))

        beta2_f, _ = _ols_path(x2[tr], perf_std[tr])
        pred2 = (x2[te] @ beta2_f) + (perf_std[tr].mean() - (x2[tr].mean(axis=0) @ beta2_f))
        sse_perf += float(np.sum((perf_std[te] - pred2) ** 2))

    q2_deliv = 1.0 - sse_deliv / sso_deliv
    q2_perf = 1.0 - sse_perf / sso_perf

    # 5,000-sample vector-friendly Bootstrap
    rng = np.random.default_rng(seed)
    boot_stats = np.zeros((n_bootstrap, 6), dtype=float)
    boot_dims = np.zeros((n_bootstrap, len(dims)), dtype=float)

    for b_idx in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        bb1, _ = _ols_path(x1[idx], deliv_std[idx])
        bb2, _ = _ols_path(x2[idx], perf_std[idx])
        bb_dims, _ = _ols_path(x_dims[idx], deliv_std[idx])
        boot_stats[b_idx] = [bb1[0], bb1[1], bb1[2], bb2[0], bb2[1], bb1[0] * bb2[1]]
        boot_dims[b_idx] = bb_dims

    path_names = [
        "Maturity -> Delivery (a)",
        "Governance D6 -> Delivery",
        "Moderation (Maturity x D6) -> Delivery",
        "Maturity -> Performance (c' direct)",
        "Delivery -> Performance (b)",
        "Indirect Mediation (a x b)",
    ]
    point_vals = [a_path, gov_path, mod_path, c_prime_path, b_path, indirect_ab]

    path_rows: list[dict[str, Any]] = []
    for j, (pname, pt) in enumerate(zip(path_names, point_vals)):
        draws = boot_stats[:, j]
        se = float(np.std(draws, ddof=1))
        t_val = pt / se if se > 0 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_val))))
        ci_lo, ci_hi = np.percentile(draws, [2.5, 97.5])
        path_rows.append(
            {
                "path": pname,
                "beta": round(pt, 4),
                "boot_se": round(se, 4),
                "t_stat": round(t_val, 3),
                "p_value": round(p_val, 6),
                "ci_2_5": round(float(ci_lo), 4),
                "ci_97_5": round(float(ci_hi), 4),
                "significant_95": bool(ci_lo > 0 or ci_hi < 0),
            }
        )

    dim_rows: list[dict[str, Any]] = []
    for j, d in enumerate(dims):
        pt = float(b_dims[j])
        draws = boot_dims[:, j]
        se = float(np.std(draws, ddof=1))
        t_val = pt / se if se > 0 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_val))))
        ci_lo, ci_hi = np.percentile(draws, [2.5, 97.5])
        dim_rows.append(
            {
                "dimension": d,
                "beta": round(pt, 4),
                "boot_se": round(se, 4),
                "t_stat": round(t_val, 3),
                "p_value": round(p_val, 6),
                "ci_2_5": round(float(ci_lo), 4),
                "ci_97_5": round(float(ci_hi), 4),
            }
        )

    return {
        "measurement": meas,
        "n_bootstrap": n_bootstrap,
        "structural_paths": pd.DataFrame(path_rows),
        "dimension_paths": pd.DataFrame(dim_rows),
        "r2_delivery": round(r2_deliv, 4),
        "r2_performance": round(r2_perf, 4),
        "r2_dimensions_delivery": round(r2_dims, 4),
        "q2_delivery": round(q2_deliv, 4),
        "q2_performance": round(q2_perf, 4),
        "mediation_vaf": round(float(vaf), 4),
    }


# ------------------------------------------------------------------
# fsQCA: Fuzzy-Set Calibration, Necessity & Quine-McCluskey Truth Table
# ------------------------------------------------------------------

def calibrate_fuzzy_logistic(series: pd.Series, q_low: float = 0.05, q_mid: float = 0.50, q_high: float = 0.95) -> pd.Series:
    """Direct logistic fuzzy-set calibration into [0, 1] using empirical percentile anchors."""
    arr = series.to_numpy(dtype=float)
    a_low, a_mid, a_high = np.quantile(arr, [q_low, q_mid, q_high])

    def _scalar_log_odds(x: float) -> float:
        if x >= a_mid:
            denom = max(a_high - a_mid, 1e-6)
            return ((x - a_mid) / denom) * np.log(0.95 / 0.05)
        denom = max(a_mid - a_low, 1e-6)
        return ((x - a_mid) / denom) * np.log(0.95 / 0.05)

    lo = np.array([_scalar_log_odds(float(v)) for v in arr], dtype=float)
    membership = 1.0 / (1.0 + np.exp(-np.clip(lo, -20.0, 20.0)))
    return pd.Series(membership, index=series.index)


def _fuzzy_consistency_coverage(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Sufficiency consistency = sum(min(x, y)) / sum(x); coverage = sum(min(x, y)) / sum(y)."""
    inter = np.minimum(x, y).sum()
    cons = float(inter / x.sum()) if x.sum() > 0 else 0.0
    cov = float(inter / y.sum()) if y.sum() > 0 else 0.0
    return cons, cov


def _quine_mccluskey(minterms: list[tuple[int, ...]], n_vars: int) -> list[tuple[int, ...]]:
    """Quine-McCluskey prime implicant minimization over {-1: don't care, 0: negated, 1: present}."""
    if not minterms:
        return []
    current = set(minterms)
    primes: set[tuple[int, ...]] = set()

    while current:
        used: set[tuple[int, ...]] = set()
        next_round: set[tuple[int, ...]] = set()
        terms_list = sorted(current)
        for i in range(len(terms_list)):
            for j in range(i + 1, len(terms_list)):
                t1, t2 = terms_list[i], terms_list[j]
                diffs = [k for k in range(n_vars) if t1[k] != t2[k]]
                if len(diffs) == 1 and t1[diffs[0]] != -1 and t2[diffs[0]] != -1:
                    merged = list(t1)
                    merged[diffs[0]] = -1
                    next_round.add(tuple(merged))
                    used.add(t1)
                    used.add(t2)
        primes.update(current - used)
        current = next_round
    return sorted(primes)


def run_fsqca(
    firm_df: pd.DataFrame,
    outcome_col: str = "organizational_performance",
    freq_threshold: int = 2,
    consistency_threshold: float = 0.80,
    pri_threshold: float = 0.65,
) -> dict[str, Any]:
    """Execute fsQCA: calibration, necessity analysis, truth table, and Quine-McCluskey recipes."""
    conditions = list(DIMENSIONS.keys())
    calibrated = pd.DataFrame(index=firm_df.index)
    for c in conditions:
        calibrated[c] = calibrate_fuzzy_logistic(firm_df[c])
    calibrated["OUTCOME"] = calibrate_fuzzy_logistic(firm_df[outcome_col])

    y = calibrated["OUTCOME"].to_numpy(dtype=float)

    # 1. Necessity analysis (consistency_necessity = sum(min(X, Y)) / sum(Y))
    nec_rows: list[dict[str, Any]] = []
    for c in conditions:
        x = calibrated[c].to_numpy(dtype=float)
        for label, vec in [(c, x), (f"~{c}", 1.0 - x)]:
            inter = np.minimum(vec, y).sum()
            nec_cons = float(inter / y.sum()) if y.sum() > 0 else 0.0
            nec_cov = float(inter / vec.sum()) if vec.sum() > 0 else 0.0
            nec_rows.append(
                {
                    "condition": label,
                    "necessity_consistency": round(nec_cons, 4),
                    "necessity_coverage": round(nec_cov, 4),
                    "is_necessary_090": bool(nec_cons >= 0.90),
                }
            )
    necessity_df = pd.DataFrame(nec_rows)

    # 2. Truth table across 2^7 = 128 corners
    x_mat = calibrated[conditions].to_numpy(dtype=float)
    truth_rows: list[dict[str, Any]] = []
    positive_corners: list[tuple[int, ...]] = []
    remainder_corners: list[tuple[int, ...]] = []

    for corner in product([0, 1], repeat=len(conditions)):
        c_arr = np.array(corner, dtype=int)
        # Corner membership = min across conditions of x_j (if 1) or 1 - x_j (if 0)
        corner_vecs = np.where(c_arr[None, :] == 1, x_mat, 1.0 - x_mat)
        mem = corner_vecs.min(axis=1)
        freq = int(np.sum(mem > 0.5))
        cons, cov = _fuzzy_consistency_coverage(mem, y)
        cons_neg, _ = _fuzzy_consistency_coverage(mem, 1.0 - y)
        pri = float((np.minimum(mem, y).sum() - np.minimum(mem, np.minimum(y, 1.0 - y)).sum()) /
                    max(mem.sum() - np.minimum(mem, np.minimum(y, 1.0 - y)).sum(), 1e-9)) if mem.sum() > 0 else 0.0

        include = bool(freq >= freq_threshold and cons >= consistency_threshold and pri >= pri_threshold)
        if include:
            positive_corners.append(corner)
        elif freq < freq_threshold:
            remainder_corners.append(corner)

        if freq > 0:
            truth_rows.append(
                {
                    "configuration": "".join(str(b) for b in corner),
                    "freq": freq,
                    "raw_consistency": round(cons, 4),
                    "pri_consistency": round(max(0.0, pri), 4),
                    "outcome_include": int(include),
                }
            )

    truth_table = pd.DataFrame(truth_rows).sort_values(["outcome_include", "freq", "raw_consistency"], ascending=False)

    # 3. Quine-McCluskey Complex Solution & Parsimonious Solution
    complex_primes = _quine_mccluskey(positive_corners, len(conditions))
    parsimonious_primes = _quine_mccluskey(positive_corners + remainder_corners, len(conditions))
    # Keep parsimonious prime implicants that actually cover at least one positive corner
    parsimonious_filtered = [
        p for p in parsimonious_primes
        if any(all(p[k] == -1 or p[k] == c[k] for k in range(len(conditions))) for c in positive_corners)
    ]

    def _score_recipes(primes: list[tuple[int, ...]], sol_type: str) -> tuple[list[dict[str, Any]], float, float]:
        recipes: list[dict[str, Any]] = []
        union_mem = np.zeros(len(y), dtype=float)
        term_mems: list[np.ndarray] = []
        for p in primes:
            parts: list[str] = []
            vec = np.ones(len(y), dtype=float)
            for k, bit in enumerate(p):
                if bit == 1:
                    parts.append(conditions[k])
                    vec = np.minimum(vec, x_mat[:, k])
                elif bit == 0:
                    parts.append(f"~{conditions[k]}")
                    vec = np.minimum(vec, 1.0 - x_mat[:, k])
            term_mems.append(vec)
            union_mem = np.maximum(union_mem, vec)

        for idx, (p, vec) in enumerate(zip(primes, term_mems)):
            parts = [conditions[k] if b == 1 else f"~{conditions[k]}" for k, b in enumerate(p) if b != -1]
            cons, raw_cov = _fuzzy_consistency_coverage(vec, y)
            others = np.zeros(len(y), dtype=float)
            for j, ov in enumerate(term_mems):
                if j != idx:
                    others = np.maximum(others, ov)
            uniq_cov = float(max(0.0, raw_cov - _fuzzy_consistency_coverage(np.minimum(vec, others), y)[1]))
            recipes.append(
                {
                    "solution_type": sol_type,
                    "recipe": " * ".join(parts) if parts else "UNIVERSAL",
                    "consistency": round(cons, 4),
                    "raw_coverage": round(raw_cov, 4),
                    "unique_coverage": round(uniq_cov, 4),
                }
            )
        sol_cons, sol_cov = _fuzzy_consistency_coverage(union_mem, y) if primes else (0.0, 0.0)
        return recipes, round(sol_cons, 4), round(sol_cov, 4)

    comp_recipes, comp_cons, comp_cov = _score_recipes(complex_primes, "Complex")
    pars_recipes, pars_cons, pars_cov = _score_recipes(parsimonious_filtered, "Parsimonious")

    return {
        "calibrated_data": calibrated,
        "necessity_table": necessity_df,
        "truth_table": truth_table,
        "solutions_table": pd.DataFrame(comp_recipes + pars_recipes),
        "complex_solution_consistency": comp_cons,
        "complex_solution_coverage": comp_cov,
        "parsimonious_solution_consistency": pars_cons,
        "parsimonious_solution_coverage": pars_cov,
    }

