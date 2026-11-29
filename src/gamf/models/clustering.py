"""Algorithm 2: Learned Maturity Levels via Gaussian mixtures, with data-driven K selection.

Design (justified by the parameter-recovery simulation in Phase 4):
    * Primary model ("index" feature space): an equal-variance Gaussian mixture on the Hybrid GenAI
      Maturity Index. Levels are ordered intervals of the index, so they are monotonic by construction
      and coherent with Algorithm 1.
    * Robustness models ("profile" feature space): GMM, Latent Profile Analysis (diagonal / spherical)
      and K-Means on the standardized 7-dimension profile.
    * K selection: BIC and ICL across K = 2..7, constrained by a minimum class size and bootstrap
      stability (adjusted Rand index). A theory-driven K (e.g. 5 levels) can be fixed instead; the
      data-driven recommendation is always reported alongside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    cohen_kappa_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from gamf.config import DIMENSIONS, MATURITY_LEVELS, RANDOM_SEED

FEATURE_SPACES = ("index", "profile")


def level_labels_for_k(k: int) -> dict[int, str]:
    """Ordinal level names for K levels; K=5 uses the GAMF names, other K pick evenly spaced names."""
    names = [MATURITY_LEVELS[i].split(": ", 1)[1] for i in sorted(MATURITY_LEVELS)]
    if k == len(names):
        picks = names
    else:
        picks = [names[int(round(i))] for i in np.linspace(0, len(names) - 1, k)]
        # Avoid duplicate names when K > 5
        if len(set(picks)) < k:
            picks = [f"Stage {i + 1}" for i in range(k)]
    return {i + 1: f"Level {i + 1}: {name}" for i, name in enumerate(picks)}


@dataclass
class MaturityClusterBundle:
    """Fitted level model. `predict_levels` only needs the D1..D7 columns."""

    scaler: StandardScaler | None
    gmm: GaussianMixture
    component_to_level: dict[int, int]
    feature_cols: list[str]
    feature_space: str = "profile"
    index_weights: np.ndarray | None = None
    level_labels: dict[int, str] = field(default_factory=lambda: dict(MATURITY_LEVELS))
    selection: dict[str, Any] = field(default_factory=dict)

    @property
    def n_levels(self) -> int:
        return len(self.component_to_level)

    def features(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature_cols].to_numpy(dtype=float)
        if self.feature_space == "index":
            if self.index_weights is None:
                raise ValueError("Index feature space requires index_weights.")
            return (x @ self.index_weights).reshape(-1, 1)
        assert self.scaler is not None
        return self.scaler.transform(x)

    def predict_levels(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Predict ordered maturity levels (1..K), level-ordered posterior probabilities, and labels."""
        x = self.features(df)
        raw_comp = self.gmm.predict(x)
        raw_probs = self.gmm.predict_proba(x)
        inv_map = {lvl: comp for comp, lvl in self.component_to_level.items()}
        ordered_probs = np.column_stack([raw_probs[:, inv_map[lvl]] for lvl in range(1, self.n_levels + 1)])
        levels = np.array([self.component_to_level[int(c)] for c in raw_comp], dtype=int)
        labels = [self.level_labels[int(lvl)] for lvl in levels]
        return levels, ordered_probs, labels


def assign_maturity_levels(
    raw_labels: np.ndarray,
    maturity_scores: np.ndarray,
) -> tuple[np.ndarray, dict[int, int]]:
    """Map unordered cluster IDs monotonically to Level 1..K by ascending mean maturity score."""
    unique_clusters = np.unique(raw_labels)
    cluster_means = {int(c): float(np.mean(maturity_scores[raw_labels == c])) for c in unique_clusters}
    ordered = sorted(cluster_means.items(), key=lambda kv: kv[1])
    comp_to_level = {comp_id: idx + 1 for idx, (comp_id, _) in enumerate(ordered)}
    mapped = np.array([comp_to_level[int(c)] for c in raw_labels], dtype=int)
    return mapped, comp_to_level


def _classification_entropy(probs: np.ndarray) -> float:
    """Normalized mixture classification entropy in [0, 1] (higher = sharper class separation)."""
    n, k = probs.shape
    if k <= 1:
        return 1.0
    p = np.clip(probs, 1e-12, 1.0)
    raw_ent = -np.sum(p * np.log(p))
    return float(1.0 - raw_ent / (n * np.log(k)))


def _icl(model: GaussianMixture, x: np.ndarray) -> float:
    """Integrated Completed Likelihood (Biernacki et al., 2000): BIC + 2 x classification entropy."""
    p = np.clip(model.predict_proba(x), 1e-12, 1.0)
    return float(model.bic(x) + 2.0 * -np.sum(p * np.log(p)))


def _fit_gmm(x: np.ndarray, k: int, cov: str, seed: int, n_init: int = 10) -> GaussianMixture:
    return GaussianMixture(
        n_components=k,
        covariance_type=cov,
        n_init=n_init,
        max_iter=500,
        reg_covar=1e-5,
        random_state=seed,
    ).fit(x)


def bootstrap_cluster_stability(
    x: np.ndarray,
    k: int,
    covariance_type: str,
    n_boot: int = 30,
    seed: int = RANDOM_SEED,
    reference_labels: np.ndarray | None = None,
) -> tuple[float, float]:
    """Mean and SD of ARI between the full-data partition and partitions from bootstrap refits."""
    rng = np.random.default_rng(seed)
    if reference_labels is None:
        reference_labels = _fit_gmm(x, k, covariance_type, seed).predict(x)
    scores = []
    n = len(x)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        model = _fit_gmm(x[idx], k, covariance_type, seed + b + 1, n_init=3)
        scores.append(adjusted_rand_score(reference_labels, model.predict(x)))
    return float(np.mean(scores)), float(np.std(scores, ddof=1))


def select_n_levels(
    x: np.ndarray,
    k_range: range = range(2, 8),
    covariance_types: tuple[str, ...] = ("tied",),
    n_boot: int = 30,
    min_class_prop: float = 0.05,
    min_stability: float = 0.75,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit K x covariance candidates and recommend K.

    Admissible = smallest class >= min_class_prop AND mean bootstrap ARI >= min_stability.
    Recommendation = admissible candidate with the lowest BIC (falls back to lowest BIC overall).
    """
    rows: list[dict[str, Any]] = []
    for k in k_range:
        for cov in covariance_types:
            model = _fit_gmm(x, k, cov, seed)
            labels = model.predict(x)
            probs = model.predict_proba(x)
            props = np.bincount(labels, minlength=k) / len(x)
            stab_mean, stab_sd = bootstrap_cluster_stability(x, k, cov, n_boot=n_boot, seed=seed, reference_labels=labels)
            n_used = len(np.unique(labels))
            rows.append(
                {
                    "k": k,
                    "covariance_type": cov,
                    "bic": float(model.bic(x)),
                    "aic": float(model.aic(x)),
                    "icl": _icl(model, x),
                    "log_likelihood": float(model.score(x) * len(x)),
                    "entropy_r2": _classification_entropy(probs),
                    "min_class_prop": float(props.min()),
                    "n_nonempty_classes": n_used,
                    "stability_ari_mean": stab_mean,
                    "stability_ari_sd": stab_sd,
                    "silhouette": float(silhouette_score(x, labels)) if n_used > 1 else np.nan,
                }
            )
    sweep = pd.DataFrame(rows)
    sweep["admissible"] = (sweep["min_class_prop"] >= min_class_prop) & (sweep["stability_ari_mean"] >= min_stability)
    pool = sweep[sweep["admissible"]] if sweep["admissible"].any() else sweep
    best = pool.sort_values("bic").iloc[0]
    summary = {
        "recommended_k": int(best["k"]),
        "recommended_covariance": str(best["covariance_type"]),
        "bic_min_k": int(sweep.sort_values("bic").iloc[0]["k"]),
        "icl_min_k": int(sweep.sort_values("icl").iloc[0]["k"]),
        "any_admissible": bool(sweep["admissible"].any()),
        "rule": f"lowest BIC among K with min class >= {min_class_prop:.0%} and bootstrap ARI >= {min_stability}",
    }
    return sweep, summary


def fit_latent_profile_analysis(
    x_scaled: np.ndarray,
    n_profiles: int = 5,
    seed: int = RANDOM_SEED,
) -> tuple[GaussianMixture, dict[str, Any]]:
    """Latent Profile Analysis: conditionally independent (diagonal or spherical) Gaussian profiles."""
    best_lpa: GaussianMixture | None = None
    best_bic = np.inf
    best_cov = "diag"
    for cov_type in ("diag", "spherical"):
        model = _fit_gmm(x_scaled, n_profiles, cov_type, seed, n_init=20)
        bic = float(model.bic(x_scaled))
        if bic < best_bic:
            best_bic, best_lpa, best_cov = bic, model, cov_type
    assert best_lpa is not None
    labels = best_lpa.predict(x_scaled)
    probs = best_lpa.predict_proba(x_scaled)
    metrics = {
        "model": f"LPA ({best_cov})",
        "bic": float(best_lpa.bic(x_scaled)),
        "aic": float(best_lpa.aic(x_scaled)),
        "log_likelihood": float(best_lpa.score(x_scaled) * len(x_scaled)),
        "entropy_r2": _classification_entropy(probs),
        "silhouette": float(silhouette_score(x_scaled, labels)),
        "davies_bouldin": float(davies_bouldin_score(x_scaled, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(x_scaled, labels)),
    }
    return best_lpa, metrics


def _index_values(firm_df: pd.DataFrame, index_weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    cols = list(DIMENSIONS.keys())
    mat = firm_df[cols].to_numpy(dtype=float)
    if index_weights is None:
        if "hybrid_maturity_index" in firm_df.columns:
            # Recover the weights that generated the index so new firms are scored identically
            w, *_ = np.linalg.lstsq(mat, firm_df["hybrid_maturity_index"].to_numpy(dtype=float), rcond=None)
            index_weights = w
        else:
            index_weights = np.full(len(cols), 1.0 / len(cols))
    w = np.asarray(index_weights, dtype=float)
    return mat @ w, w


def compare_clustering_models(
    firm_df: pd.DataFrame,
    n_clusters: int | str = 5,
    seed: int = RANDOM_SEED,
    feature_space: str = "index",
    index_weights: np.ndarray | None = None,
    n_boot: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, MaturityClusterBundle]:
    """Select K, fit the primary level model and compare it with profile-based alternatives.

    Args:
        n_clusters: an int fixes K (theory-driven); "auto" uses the data-driven recommendation.
        feature_space: "index" (primary, 1-D mixture on the hybrid index) or "profile" (7-D GMM).
        index_weights: hybrid weights used to build the index from D1..D7 (recovered from
            `hybrid_maturity_index` if omitted).

    Returns:
        comparison_df: internal validity of each model, all evaluated in the standardized 7-D profile
            space so the numbers are comparable, plus agreement with the primary model.
        sweep_df: the K-selection table for the primary feature space.
        bundle: fitted primary model.
    """
    if feature_space not in FEATURE_SPACES:
        raise ValueError(f"feature_space must be one of {FEATURE_SPACES}")
    feature_cols = list(DIMENSIONS.keys())
    scaler = StandardScaler().fit(firm_df[feature_cols].to_numpy(dtype=float))
    x_profile = scaler.transform(firm_df[feature_cols].to_numpy(dtype=float))
    idx_vals, weights = _index_values(firm_df, index_weights)
    x_index = idx_vals.reshape(-1, 1)

    if feature_space == "index":
        x_primary, cov_types = x_index, ("tied",)
    else:
        x_primary, cov_types = x_profile, ("diag", "spherical", "tied")

    sweep_df, selection = select_n_levels(x_primary, covariance_types=cov_types, n_boot=n_boot, seed=seed)

    if n_clusters == "auto":
        k = selection["recommended_k"]
        cov = selection["recommended_covariance"]
        k_source = "data-driven"
    else:
        k = int(n_clusters)
        cov = str(sweep_df[sweep_df["k"] == k].sort_values("bic").iloc[0]["covariance_type"])
        k_source = "theory-driven (fixed)"
    selection = {**selection, "used_k": k, "used_covariance": cov, "k_source": k_source, "feature_space": feature_space}

    gmm = _fit_gmm(x_primary, k, cov, seed, n_init=30)
    primary_raw = gmm.predict(x_primary)
    primary_probs = gmm.predict_proba(x_primary)
    # Order ALL components (even ones no firm is assigned to) by posterior-weighted mean index
    weighted_means = (primary_probs * idx_vals[:, None]).sum(axis=0) / np.maximum(primary_probs.sum(axis=0), 1e-12)
    comp_to_level = {int(c): rank + 1 for rank, c in enumerate(np.argsort(weighted_means))}
    primary_levels = np.array([comp_to_level[int(c)] for c in primary_raw], dtype=int)
    stab_mean, stab_sd = bootstrap_cluster_stability(x_primary, k, cov, n_boot=n_boot, seed=seed, reference_labels=primary_raw)
    selection.update({"used_stability_ari_mean": stab_mean, "used_stability_ari_sd": stab_sd})

    truth = firm_df["true_latent_stratum"].to_numpy() if "true_latent_stratum" in firm_df.columns else None

    def _row(name: str, labels: np.ndarray, model: GaussianMixture | None, x_model: np.ndarray | None) -> dict[str, Any]:
        n_used = len(np.unique(labels))
        row = {
            "model": name,
            "k": n_used,
            "bic_own_space": float(model.bic(x_model)) if model is not None else np.nan,
            "entropy_r2": _classification_entropy(model.predict_proba(x_model)) if model is not None else np.nan,
            "silhouette_profile": float(silhouette_score(x_profile, labels)) if n_used > 1 else np.nan,
            "davies_bouldin_profile": float(davies_bouldin_score(x_profile, labels)) if n_used > 1 else np.nan,
            "calinski_harabasz_profile": float(calinski_harabasz_score(x_profile, labels)) if n_used > 1 else np.nan,
            "ari_vs_primary": float(adjusted_rand_score(primary_levels, labels)),
            "min_class_prop": float(np.min(np.unique(labels, return_counts=True)[1]) / len(labels)),
        }
        if truth is not None:
            row["ari_vs_true_strata"] = float(adjusted_rand_score(truth, labels))
            row["nmi_vs_true_strata"] = float(normalized_mutual_info_score(truth, labels))
        return row

    space_name = "Hybrid index (1-D)" if feature_space == "index" else "7-D profile"
    rows = [_row(f"GMM {space_name}, {cov} [primary]", primary_raw, gmm, x_primary)]

    if feature_space == "index":
        gmm_prof = _fit_gmm(x_profile, k, "tied", seed, n_init=20)
        rows.append(_row("GMM 7-D profile, tied", gmm_prof.predict(x_profile), gmm_prof, x_profile))
    lpa, _ = fit_latent_profile_analysis(x_profile, n_profiles=k, seed=seed)
    rows.append(_row(f"LPA 7-D profile, {lpa.covariance_type}", lpa.predict(x_profile), lpa, x_profile))
    km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(x_profile)
    rows.append(_row("K-Means 7-D profile", km.labels_, None, None))
    comparison_df = pd.DataFrame(rows)

    bundle = MaturityClusterBundle(
        scaler=scaler if feature_space == "profile" else None,
        gmm=gmm,
        component_to_level=comp_to_level,
        feature_cols=feature_cols,
        feature_space=feature_space,
        index_weights=weights if feature_space == "index" else None,
        level_labels=level_labels_for_k(k),
        selection=selection,
    )
    # Keep posterior summary for reporting
    bundle.selection["used_entropy_r2"] = _classification_entropy(primary_probs)
    return comparison_df, sweep_df, bundle


def _holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def validate_level_ordering(
    df: pd.DataFrame,
    level_col: str = "maturity_level",
    test_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test that learned levels are ordered and distinct on each variable in `test_cols`.

    Default variables: the seven dimensions plus the outcome constructs when present. (Testing the
    hybrid index itself is uninformative for index-based levels, which are index intervals by design.)

    Returns:
        summary: per variable - level means monotonic?, Kruskal-Wallis H, p, epsilon-squared, and how
            many adjacent level pairs differ significantly (one-sided Mann-Whitney, Holm-corrected).
        pairs: per variable x adjacent pair - medians, U, raw/Holm p and Cliff's delta.
    """
    if test_cols is None:
        test_cols = [c for c in list(DIMENSIONS) + ["delivery_effectiveness", "organizational_performance"] if c in df.columns]
    levels = sorted(df[level_col].unique())
    n = len(df)

    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for col in test_cols:
        groups = [df.loc[df[level_col] == lvl, col].to_numpy(dtype=float) for lvl in levels]
        means = np.array([g.mean() for g in groups])
        if len(levels) > 1:
            h_stat, h_p = kruskal(*groups)
            eps2 = float((h_stat - len(levels) + 1) / (n - len(levels)))
        else:
            h_stat, h_p, eps2 = np.nan, np.nan, np.nan
        col_pairs = []
        for lo, hi, g_lo, g_hi in zip(levels[:-1], levels[1:], groups[:-1], groups[1:]):
            u_stat, p_val = mannwhitneyu(g_hi, g_lo, alternative="greater")
            col_pairs.append(
                {
                    "variable": col,
                    "lower_level": lo,
                    "upper_level": hi,
                    "n_lower": len(g_lo),
                    "n_upper": len(g_hi),
                    "median_lower": float(np.median(g_lo)),
                    "median_upper": float(np.median(g_hi)),
                    "u_stat": float(u_stat),
                    "p_raw": float(p_val),
                    "cliffs_delta": float(2.0 * u_stat / (len(g_hi) * len(g_lo)) - 1.0),
                }
            )
        if col_pairs:
            adj = _holm(np.array([r["p_raw"] for r in col_pairs]))
            for r, a in zip(col_pairs, adj):
                r["p_holm"] = float(a)
                r["significant_0.05"] = bool(a < 0.05)
        pair_rows.extend(col_pairs)
        summary_rows.append(
            {
                "variable": col,
                "means_monotonic": bool(np.all(np.diff(means) > 0)),
                "kruskal_h": float(h_stat),
                "kruskal_p": float(h_p),
                "epsilon_squared": eps2,
                "adjacent_pairs_significant": sum(r["significant_0.05"] for r in col_pairs),
                "adjacent_pairs_total": len(col_pairs),
                "min_adjacent_cliffs_delta": min((r["cliffs_delta"] for r in col_pairs), default=np.nan),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows)


def index_band_agreement(levels: np.ndarray, index_100: np.ndarray, k: int) -> float:
    """Quadratic-weighted Cohen's kappa between learned levels and equal-width index bands (0-100)."""
    bands = np.clip((np.asarray(index_100, dtype=float) / (100.0 / k)).astype(int) + 1, 1, k)
    return float(cohen_kappa_score(levels, bands, weights="quadratic"))


def fit_gmm_maturity_levels(
    firm_df: pd.DataFrame,
    n_clusters: int | str = 5,
    seed: int = RANDOM_SEED,
    feature_space: str = "index",
    index_weights: np.ndarray | None = None,
    n_boot: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MaturityClusterBundle]:
    """Run Algorithm 2 end-to-end: select K, fit the level model, compare alternatives, assign levels."""
    comparison_df, sweep_df, bundle = compare_clustering_models(
        firm_df,
        n_clusters=n_clusters,
        seed=seed,
        feature_space=feature_space,
        index_weights=index_weights,
        n_boot=n_boot,
    )
    levels, probs, labels = bundle.predict_levels(firm_df)

    out_df = firm_df.copy()
    out_df["maturity_level"] = levels
    out_df["maturity_level_label"] = labels
    for lvl in range(1, bundle.n_levels + 1):
        out_df[f"prob_level_{lvl}"] = probs[:, lvl - 1]
    return out_df, comparison_df, sweep_df, bundle
