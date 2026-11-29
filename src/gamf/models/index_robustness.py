"""Robustness and validity analysis for the Hybrid GenAI Maturity Index (Algorithm 1).

Answers the questions an examiner asks of any composite index:
    1. Do firm rankings change if a different weighting scheme is used?      -> compare_weighting_schemes
    2. Are the data-driven (entropy) weights stable across samples?          -> bootstrap_entropy_weights
    3. How sensitive are rankings to small random changes in the weights?   -> monte_carlo_weight_perturbation
    4. How sensitive are Fuzzy AHP weights to the chosen fuzziness spread?   -> fuzziness_sensitivity
    5. Does the index relate to the outcomes it should predict?             -> criterion_validity
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from gamf.config import DIMENSIONS, RANDOM_SEED
from gamf.models.maturity_index import (
    compute_entropy_weights,
    compute_fuzzy_ahp_weights,
    compute_hybrid_weights,
    saaty_crisp_to_tfn_matrix,
)


def _rank_agreement(base: np.ndarray, other: np.ndarray, top_share: float = 0.2) -> dict[str, float]:
    """Spearman rho, Kendall tau, max rank shift and top-group overlap between two index vectors."""
    n = len(base)
    base_rank = pd.Series(base).rank(ascending=False, method="average").to_numpy()
    other_rank = pd.Series(other).rank(ascending=False, method="average").to_numpy()
    k = max(1, int(round(top_share * n)))
    top_base = set(np.argsort(-base)[:k])
    top_other = set(np.argsort(-other)[:k])
    return {
        "spearman_rho": float(spearmanr(base, other).statistic),
        "kendall_tau": float(kendalltau(base, other).statistic),
        "max_rank_shift": float(np.max(np.abs(base_rank - other_rank))),
        "mean_rank_shift": float(np.mean(np.abs(base_rank - other_rank))),
        f"top{int(top_share * 100)}_overlap": len(top_base & top_other) / k,
    }


def compare_weighting_schemes(
    firm_df: pd.DataFrame,
    ahp_weights: np.ndarray,
    ewm_weights: np.ndarray,
    active_weights: np.ndarray,
    alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> pd.DataFrame:
    """Rank agreement of alternative weighting schemes against the active hybrid index."""
    codes = list(DIMENSIONS.keys())
    mat = firm_df[codes].to_numpy(dtype=float)
    base = mat @ active_weights

    schemes: dict[str, np.ndarray] = {
        "Equal weights": np.full(len(codes), 1.0 / len(codes)),
        "Fuzzy AHP only": np.asarray(ahp_weights, dtype=float),
        "Entropy only": np.asarray(ewm_weights, dtype=float),
        "Hybrid multiplicative": compute_hybrid_weights(ahp_weights, ewm_weights, method="multiplicative"),
    }
    for a in alpha_grid:
        schemes[f"Hybrid convex a={a:.2f}"] = compute_hybrid_weights(ahp_weights, ewm_weights, alpha=a, method="convex")

    rows = []
    for name, w in schemes.items():
        rows.append(
            {
                "scheme": name,
                **{f"w_{c}": round(float(x), 6) for c, x in zip(codes, w)},
                **_rank_agreement(base, mat @ w),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_entropy_weights(
    firm_df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Nonparametric bootstrap (resampling firms) of the Entropy Weight Method weights.

    Reports point estimate, bootstrap mean/SD, percentile 95% CI, coefficient of variation, and
    how often each dimension keeps its point-estimate rank.
    """
    codes = list(DIMENSIONS.keys())
    rng = np.random.default_rng(seed)
    point = compute_entropy_weights(firm_df, dimension_codes=codes)["weights"]
    point_rank = pd.Series(point).rank(ascending=False, method="first").to_numpy()
    n = len(firm_df)
    mat = firm_df[codes].to_numpy(dtype=float)

    draws = np.empty((n_boot, len(codes)))
    same_rank = np.zeros(len(codes))
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        w = compute_entropy_weights(mat[idx], dimension_codes=codes)["weights"]
        draws[b] = w
        same_rank += pd.Series(w).rank(ascending=False, method="first").to_numpy() == point_rank

    return pd.DataFrame(
        {
            "dimension": codes,
            "ewm_weight": point,
            "boot_mean": draws.mean(axis=0),
            "boot_sd": draws.std(axis=0, ddof=1),
            "ci_low": np.percentile(draws, 2.5, axis=0),
            "ci_high": np.percentile(draws, 97.5, axis=0),
            "cv": draws.std(axis=0, ddof=1) / draws.mean(axis=0),
            "rank_stability": same_rank / n_boot,
        }
    )


def monte_carlo_weight_perturbation(
    firm_df: pd.DataFrame,
    weights: np.ndarray,
    n_sim: int = 2000,
    concentration: float = 200.0,
    n_groups: int = 5,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Perturb weights with a Dirichlet(concentration * w) draw and measure ranking stability.

    concentration=200 gives roughly +/-10-15% relative noise on weights near 1/7.
    Also reports the share of firms whose index quantile group (default quintile) changes.
    """
    codes = list(DIMENSIONS.keys())
    rng = np.random.default_rng(seed)
    mat = firm_df[codes].to_numpy(dtype=float)
    w0 = np.asarray(weights, dtype=float)
    base = mat @ w0
    base_group = pd.qcut(pd.Series(base).rank(method="first"), n_groups, labels=False).to_numpy()

    rhos = np.empty(n_sim)
    group_changes = np.empty(n_sim)
    rel_noise = np.empty(n_sim)
    for s in range(n_sim):
        w = rng.dirichlet(concentration * w0)
        idx = mat @ w
        rhos[s] = spearmanr(base, idx).statistic
        grp = pd.qcut(pd.Series(idx).rank(method="first"), n_groups, labels=False).to_numpy()
        group_changes[s] = np.mean(grp != base_group)
        rel_noise[s] = np.mean(np.abs(w - w0) / w0)

    return {
        "n_sim": n_sim,
        "concentration": concentration,
        "mean_relative_weight_change": float(rel_noise.mean()),
        "spearman_median": float(np.median(rhos)),
        "spearman_p05": float(np.percentile(rhos, 5)),
        "spearman_min": float(rhos.min()),
        "share_firms_changing_quintile_mean": float(group_changes.mean()),
        "share_firms_changing_quintile_p95": float(np.percentile(group_changes, 95)),
    }


def fuzziness_sensitivity(
    crisp_matrix: np.ndarray,
    fuzziness_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0),
    dimension_codes: list[str] | None = None,
) -> pd.DataFrame:
    """Fuzzy AHP weights recomputed for different TFN spreads around the same crisp judgments."""
    codes = dimension_codes or list(DIMENSIONS.keys())
    rows = []
    for f in fuzziness_grid:
        tfn = saaty_crisp_to_tfn_matrix(np.asarray(crisp_matrix, dtype=float), fuzziness=f)
        res = compute_fuzzy_ahp_weights(tfn_matrix=tfn, dimension_codes=codes)
        rows.append({"fuzziness": f, **{c: float(w) for c, w in zip(codes, res.weights)}})
    out = pd.DataFrame(rows)
    ref = out.iloc[0][codes].to_numpy(dtype=float)
    out["max_abs_change_vs_first"] = [float(np.max(np.abs(r - ref))) for r in out[codes].to_numpy(dtype=float)]
    return out


def criterion_validity(
    scored_df: pd.DataFrame,
    index_cols: list[str] | None = None,
    outcome_cols: tuple[str, ...] = ("delivery_effectiveness", "organizational_performance"),
) -> pd.DataFrame:
    """Spearman correlation of each index variant with outcome constructs (if present)."""
    index_cols = index_cols or [
        c
        for c in ("hybrid_maturity_index", "convex_hybrid_index", "ahp_only_index", "ewm_only_index", "equal_weight_index")
        if c in scored_df.columns
    ]
    rows = []
    for idx in index_cols:
        for out in outcome_cols:
            if out not in scored_df.columns:
                continue
            res = spearmanr(scored_df[idx], scored_df[out])
            rows.append({"index": idx, "outcome": out, "spearman_rho": float(res.statistic), "p_value": float(res.pvalue)})
    return pd.DataFrame(rows)


def run_index_robustness_suite(
    scored_df: pd.DataFrame,
    weights_meta: dict[str, Any],
    crisp_matrix: np.ndarray | None = None,
    n_boot: int = 1000,
    n_sim: int = 2000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run all robustness checks from the Phase 3 metadata produced by compute_hybrid_maturity_index."""
    codes = list(DIMENSIONS.keys())
    ahp_w = np.array([weights_meta["fuzzy_ahp"]["weights"][c] for c in codes])
    ewm_w = np.array([weights_meta["entropy_ewm"]["weights"][c] for c in codes])
    active_key = (
        "hybrid_multiplicative_weights"
        if weights_meta.get("active_method", "multiplicative") == "multiplicative"
        else "hybrid_convex_weights"
    )
    active_w = np.array([weights_meta[active_key][c] for c in codes])

    df = scored_df.copy()
    df["equal_weight_index"] = df[codes].mean(axis=1)

    result: dict[str, Any] = {
        "scheme_comparison": compare_weighting_schemes(df, ahp_w, ewm_w, active_w),
        "entropy_bootstrap": bootstrap_entropy_weights(df, n_boot=n_boot, seed=seed),
        "weight_perturbation": monte_carlo_weight_perturbation(df, active_w, n_sim=n_sim, seed=seed),
        "criterion_validity": criterion_validity(df),
    }
    if crisp_matrix is not None:
        result["fuzziness_sensitivity"] = fuzziness_sensitivity(crisp_matrix, dimension_codes=codes)
    return result
