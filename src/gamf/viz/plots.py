"""Publication-quality Matplotlib visualization helpers for GAMF."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gamf.config import DIMENSIONS, DIMENSION_LABELS, FIGURES_DIR


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save a figure cleanly to the legacy SYNTHETIC reports folder (config.FIGURES_DIR)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return path


def plot_dimension_correlations(firm_df: pd.DataFrame, filename: str = "phase02_dimension_correlations.png") -> Path:
    """Plot correlation matrix across D1-D7 and outcome constructs."""
    cols = list(DIMENSIONS.keys()) + ["delivery_effectiveness", "organizational_performance"]
    corr = firm_df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("GAMF Construct Correlation Matrix")
    fig.tight_layout()
    path = save_figure(fig, filename)
    plt.close(fig)
    return path


def plot_hybrid_weights_comparison(
    weights_meta: dict,
    filename: str = "phase03_hybrid_weights.png",
) -> Path:
    """Bar chart comparing Fuzzy AHP, Entropy Weight Method, and Hybrid weights."""
    codes = weights_meta["dimension_codes"]
    ahp = [weights_meta["fuzzy_ahp"]["weights"][c] for c in codes]
    ewm = [weights_meta["entropy_ewm"]["weights"][c] for c in codes]
    hyb = [weights_meta["hybrid_multiplicative_weights"][c] for c in codes]

    x = np.arange(len(codes))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, ahp, width, label="Fuzzy AHP (Expert)")
    ax.bar(x, ewm, width, label="Entropy EWM (Data)")
    ax.bar(x + width, hyb, width, label="Hybrid (Multiplicative)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{DIMENSION_LABELS[c]}" for c in codes], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Normalized Weight")
    ax.set_title("Algorithm 1: Dimension Weight Comparison (Fuzzy AHP vs. EWM vs. Hybrid)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = save_figure(fig, filename)
    plt.close(fig)
    return path


def plot_maturity_radar_profiles(
    clustered_df: pd.DataFrame,
    filename: str = "phase04_gmm_radar_profiles.png",
) -> Path:
    """Radar chart of mean dimension profiles across GMM Maturity Levels 1-5."""
    dims = list(DIMENSIONS.keys())
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw={"polar": True})
    for lvl in sorted(clustered_df["maturity_level"].unique()):
        sub = clustered_df[clustered_df["maturity_level"] == lvl]
        vals = sub[dims].mean().tolist()
        vals += vals[:1]
        label = sub["maturity_level_label"].iloc[0]
        ax.plot(angles, vals, linewidth=2, label=f"{label} (n={len(sub)})")
        ax.fill(angles, vals, alpha=0.10)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{d}: {DIMENSION_LABELS[d]}" for d in dims], fontsize=8)
    ax.set_ylim(1, 5)
    n_levels = clustered_df["maturity_level"].nunique()
    ax.set_title(f"Algorithm 2: Learned Maturity Level Profiles (Levels 1-{n_levels})", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    fig.tight_layout()
    path = save_figure(fig, filename)
    plt.close(fig)
    return path

