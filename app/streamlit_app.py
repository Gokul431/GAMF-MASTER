"""Phase 9: Interactive Streamlit Dashboard for the GenAI Adoption and Maturity Framework (GAMF)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from gamf.config import (
    DIMENSIONS,
    DIMENSION_LABELS,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
)
from gamf.models.recommender import generate_counterfactual_recommendations
from gamf.schema import load_questionnaire_spec


@st.cache_resource
def load_artifacts():
    weights_meta = json.loads((MODELS_DIR / "maturity_weights.json").read_text(encoding="utf-8"))
    cluster_bundle = joblib.load(MODELS_DIR / "gmm_classifier.joblib")
    mpi_deliv = joblib.load(MODELS_DIR / "mpi_net_delivery.joblib")
    mpi_perf = joblib.load(MODELS_DIR / "mpi_net_performance.joblib")
    firm_df = pd.read_parquet(PROCESSED_DIR / "firm_maturity_levels.parquet")
    return weights_meta, cluster_bundle, mpi_deliv, mpi_perf, firm_df


def _plot_radar(profile: dict[str, float], peer_mean: dict[str, float]):
    dims = list(DIMENSIONS.keys())
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]
    vals = [profile[d] for d in dims] + [profile[dims[0]]]
    peers = [peer_mean[d] for d in dims] + [peer_mean[dims[0]]]

    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"polar": True})
    ax.plot(angles, vals, linewidth=2.5, color="#2563eb", label="Target Organization")
    ax.fill(angles, vals, alpha=0.2, color="#2563eb")
    ax.plot(angles, peers, linewidth=1.8, linestyle="--", color="#64748b", label="Benchmark Mean")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{d}\n{DIMENSION_LABELS[d]}" for d in dims], fontsize=8)
    ax.set_ylim(1, 5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), fontsize=8)
    return fig


def main():
    st.set_page_config(page_title="GAMF Research Dashboard", layout="wide")
    st.title("GenAI Adoption and Maturity Framework (GAMF)")
    st.caption(
        "Empirical assessment, GMM maturity classification, MPI-Net prediction + SHAP, "
        "counterfactual roadmaps, and multi-dataset empirical evidence."
    )

    try:
        weights_meta, cluster_bundle, mpi_deliv, mpi_perf, firm_df = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Required model/data artifacts not found ({exc}). Execute Phases 1-8 notebooks first.")
        return

    weights_map = weights_meta["hybrid_multiplicative_weights"]

    # Sidebar: Assessment Input Mode
    st.sidebar.header("Organization Profile Input")
    input_mode = st.sidebar.radio("Input Mode", ["7-Dimension Sliders", "30-Indicator Questionnaire"])

    profile_7d: dict[str, float] = {}
    if input_mode == "7-Dimension Sliders":
        for d in DIMENSIONS:
            profile_7d[d] = st.sidebar.slider(
                f"{d}: {DIMENSION_LABELS[d]}",
                min_value=1.0,
                max_value=5.0,
                value=round(float(firm_df[d].median()), 2),
                step=0.1,
            )
    else:
        specs = {s.question_id: s for s in load_questionnaire_spec()}
        for d, q_ids in DIMENSIONS.items():
            with st.sidebar.expander(f"{d}: {DIMENSION_LABELS[d]}"):
                vals = []
                for q in q_ids:
                    v = st.selectbox(
                        f"{q}: {specs[q].question_text[:60]}...",
                        options=[1, 2, 3, 4, 5, "Not sure / Not applicable"],
                        index=2,
                        key=f"q_{q}",
                    )
                    if isinstance(v, int):
                        vals.append(float(v))
                profile_7d[d] = float(np.mean(vals)) if vals else 3.0

    budget = st.sidebar.slider("Recommendation Effort Budget (Sum of Delta)", 0.5, 2.5, 1.5, 0.25)

    # Evaluate selected profile
    input_df = pd.DataFrame([profile_7d])
    hybrid_idx = float(sum(profile_7d[d] * weights_map[d] for d in DIMENSIONS))
    levels, probs, labels = cluster_bundle.predict_levels(input_df)
    pred_deliv = float(mpi_deliv.predict(input_df)[0])
    pred_perf = float(mpi_perf.predict(input_df)[0])
    shap_perf = mpi_perf.explain_shap(input_df, max_rows=1)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Maturity Assessment",
        "MPI-Net & SHAP",
        "Counterfactual Roadmap",
        "Empirical Research & Datasets",
    ])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hybrid Maturity Index", f"{hybrid_idx:.2f} / 5.00", f"{((hybrid_idx - 1)/4)*100:.1f}%")
        c2.metric("GMM Maturity Level", labels[0])
        c3.metric("Predicted Delivery Effectiveness", f"{pred_deliv:.2f} / 5.00")
        c4.metric("Predicted Org Performance", f"{pred_perf:.2f} / 5.00")

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            peer_means = {d: float(firm_df[d].mean()) for d in DIMENSIONS}
            st.pyplot(_plot_radar(profile_7d, peer_means))
        with col_r:
            st.subheader("GMM Posterior Level Probabilities")
            prob_df = pd.DataFrame({
                "Maturity Level": [f"Level {i}" for i in range(1, len(probs[0]) + 1)],
                "Posterior Probability": probs[0],
            })
            st.bar_chart(prob_df.set_index("Maturity Level"))
            st.subheader("Hybrid Dimension Weights")
            w_df = pd.DataFrame({
                "Dimension": [f"{d}: {DIMENSION_LABELS[d]}" for d in DIMENSIONS],
                "Weight": [weights_map[d] for d in DIMENSIONS],
            })
            st.dataframe(w_df, hide_index=True, use_container_width=True)

    with tab2:
        st.subheader("MPI-Net Stacked Ensemble Performance & Local SHAP Drivers")
        dim_shap_vals = shap_perf["dimension_shap"][0]
        shap_df = pd.DataFrame({
            "Dimension": [f"{d}: {DIMENSION_LABELS[d]}" for d in DIMENSIONS],
            "SHAP Contribution to Org Performance": dim_shap_vals,
        }).sort_values("SHAP Contribution to Org Performance", ascending=True)

        fig, ax = plt.subplots(figsize=(8, 4.2))
        colors = ["#ef4444" if v < 0 else "#10b981" for v in shap_df["SHAP Contribution to Org Performance"]]
        ax.barh(shap_df["Dimension"], shap_df["SHAP Contribution to Org Performance"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Value (Impact on Predicted Organizational Performance)")
        ax.set_title("Local SHAP Dimension Contributions")
        st.pyplot(fig)

        cv_path = METRICS_DIR / "phase05_mpi_net_cv_metrics.csv"
        if cv_path.exists():
            st.subheader("5-Fold Firm-Grouped Cross-Validation Benchmarks")
            cv_df = pd.read_csv(cv_path)
            st.dataframe(cv_df[cv_df["fold"] == 0], hide_index=True, use_container_width=True)

    with tab3:
        st.subheader("Algorithm 5: Ranked Counterfactual Improvement Recommendations")
        recs = generate_counterfactual_recommendations(
            profile_7d=profile_7d,
            mpi_delivery=mpi_deliv,
            mpi_performance=mpi_perf,
            cluster_bundle=cluster_bundle,
            weights_map=weights_map,
            max_effort_budget=budget,
            top_k=8,
        )
        rec_df = recs["recommendations"]
        st.dataframe(
            rec_df[[
                "intervention",
                "effort_cost",
                "delta_delivery",
                "delta_performance",
                "roi_per_unit_effort",
                "new_level_label",
                "recommended_action",
            ]],
            hide_index=True,
            use_container_width=True,
        )

    with tab4:
        st.subheader("DiD Causal Estimates, PLS-SEM, fsQCA & Dataset Inventory")
        did_path = METRICS_DIR / "phase06_did_summary.json"
        if did_path.exists():
            st.markdown("**Staggered Difference-in-Differences Summary**")
            st.json(json.loads(did_path.read_text(encoding="utf-8")))

        sem_path = METRICS_DIR / "phase07_structural_paths.csv"
        if sem_path.exists():
            st.markdown("**PLS-SEM Structural Paths (5,000 Bootstrap Samples)**")
            st.dataframe(pd.read_csv(sem_path), hide_index=True, use_container_width=True)

        fsqca_path = METRICS_DIR / "phase07_fsqca_solutions.csv"
        if fsqca_path.exists():
            st.markdown("**fsQCA Configurational Recipes**")
            st.dataframe(pd.read_csv(fsqca_path), hide_index=True, use_container_width=True)

        inv_path = PROJECT_ROOT / "DATASET_INVENTORY_2.md"
        if inv_path.exists():
            with st.expander("Dataset Inventory Report (DATASET_INVENTORY_2.md)"):
                st.markdown(inv_path.read_text(encoding="utf-8")[:4000])


if __name__ == "__main__":
    main()

