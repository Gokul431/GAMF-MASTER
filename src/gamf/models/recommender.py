"""Algorithm 5: GAMF Counterfactual Recommendation Engine."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from gamf.config import DIMENSIONS, DIMENSION_LABELS
from gamf.models.clustering import MaturityClusterBundle
from gamf.models.maturity_index import compute_hybrid_maturity_index
from gamf.models.mpi_net import MPINetModelBundle

ACTION_TEMPLATES: dict[str, str] = {
    "D1": "Establish formal GenAI adoption roadmap with executive sponsorship and ring-fenced budget.",
    "D2": "Approve enterprise GenAI IDE plugins and integrate assistants directly into CI/CD developer workflows.",
    "D3": "Structure internal technical documentation and RAG knowledge bases with access-controlled indexing.",
    "D4": "Launch role-based prompt/GenAI engineering training and internal communities of practice.",
    "D5": "Expand GenAI beyond coding into requirements analysis, architecture design, automated testing, and reviews.",
    "D6": "Publish GenAI governance policies, PII/IP safeguards, mandatory human review gates, and risk ownership.",
    "D7": "Track cycle-time, defect-resolution, and ROI KPIs systematically to refine GenAI investment strategy.",
}


def generate_counterfactual_recommendations(
    profile_7d: dict[str, float] | pd.Series,
    mpi_delivery: MPINetModelBundle,
    mpi_performance: MPINetModelBundle,
    cluster_bundle: MaturityClusterBundle,
    weights_map: dict[str, float] | None = None,
    context: dict[str, str] | None = None,
    max_effort_budget: float = 1.5,
    top_k: int = 8,
) -> dict[str, Any]:
    """Simulate counterfactual dimension improvements and rank actions by expected performance gain.

    Evaluates:
        - Single-dimension upgrades (+0.5, +1.0, +1.5 capped at 5.0)
        - Two-dimension paired upgrades within effort budget (sum of deltas <= max_effort_budget)
    """
    dims = list(DIMENSIONS.keys())
    base_vec = np.array([float(np.clip(profile_7d[d], 1.0, 5.0)) for d in dims], dtype=float)

    def _score_profile(vec: np.ndarray) -> dict[str, Any]:
        row = {d: float(vec[i]) for i, d in enumerate(dims)}
        if context:
            row.update(context)
        df_row = pd.DataFrame([row])

        if weights_map:
            idx_val = float(sum(vec[i] * weights_map[d] for i, d in enumerate(dims)))
        else:
            scored, _ = compute_hybrid_maturity_index(df_row)
            idx_val = float(scored["hybrid_maturity_index"].iloc[0])

        lvls, probs, labels = cluster_bundle.predict_levels(df_row)
        deliv = float(mpi_delivery.predict(df_row)[0])
        perf = float(mpi_performance.predict(df_row)[0])
        return {
            "maturity_index": idx_val,
            "level": int(lvls[0]),
            "level_label": str(labels[0]),
            "level_probs": probs[0].tolist(),
            "delivery_effectiveness": deliv,
            "organizational_performance": perf,
        }

    baseline = _score_profile(base_vec)

    candidates: list[dict[str, Any]] = []
    # 1. Single-dimension interventions
    for i, d in enumerate(dims):
        for delta in (0.5, 1.0, 1.5):
            if delta > max_effort_budget + 1e-9:
                continue
            new_val = min(5.0, base_vec[i] + delta)
            actual_delta = new_val - base_vec[i]
            if actual_delta < 0.15:
                continue
            cf_vec = base_vec.copy()
            cf_vec[i] = new_val
            res = _score_profile(cf_vec)
            perf_gain = res["organizational_performance"] - baseline["organizational_performance"]
            deliv_gain = res["delivery_effectiveness"] - baseline["delivery_effectiveness"]
            candidates.append(
                {
                    "intervention": f"Improve {d} (+{actual_delta:.2f})",
                    "dimensions_changed": d,
                    "dimension_labels": DIMENSION_LABELS[d],
                    "effort_cost": round(actual_delta, 3),
                    "baseline_score": round(base_vec[i], 3),
                    "target_score": round(new_val, 3),
                    "new_maturity_index": round(res["maturity_index"], 4),
                    "maturity_index_gain": round(res["maturity_index"] - baseline["maturity_index"], 4),
                    "new_level": res["level"],
                    "new_level_label": res["level_label"],
                    "level_jump": res["level"] - baseline["level"],
                    "pred_delivery": round(res["delivery_effectiveness"], 4),
                    "delta_delivery": round(deliv_gain, 4),
                    "pred_performance": round(res["organizational_performance"], 4),
                    "delta_performance": round(perf_gain, 4),
                    "roi_per_unit_effort": round(perf_gain / actual_delta, 4),
                    "recommended_action": ACTION_TEMPLATES[d],
                }
            )

    # 2. Paired two-dimension interventions (+0.5 each or +0.5/+1.0 within budget)
    for (i, d1), (j, d2) in combinations(enumerate(dims), 2):
        for step1, step2 in ((0.5, 0.5), (0.75, 0.75)):
            if step1 + step2 > max_effort_budget + 1e-9:
                continue
            nv1, nv2 = min(5.0, base_vec[i] + step1), min(5.0, base_vec[j] + step2)
            ad1, ad2 = nv1 - base_vec[i], nv2 - base_vec[j]
            total_effort = ad1 + ad2
            if ad1 < 0.15 or ad2 < 0.15:
                continue
            cf_vec = base_vec.copy()
            cf_vec[i], cf_vec[j] = nv1, nv2
            res = _score_profile(cf_vec)
            perf_gain = res["organizational_performance"] - baseline["organizational_performance"]
            deliv_gain = res["delivery_effectiveness"] - baseline["delivery_effectiveness"]
            candidates.append(
                {
                    "intervention": f"Improve {d1} (+{ad1:.2f}) & {d2} (+{ad2:.2f})",
                    "dimensions_changed": f"{d1}, {d2}",
                    "dimension_labels": f"{DIMENSION_LABELS[d1]} + {DIMENSION_LABELS[d2]}",
                    "effort_cost": round(total_effort, 3),
                    "baseline_score": np.nan,
                    "target_score": np.nan,
                    "new_maturity_index": round(res["maturity_index"], 4),
                    "maturity_index_gain": round(res["maturity_index"] - baseline["maturity_index"], 4),
                    "new_level": res["level"],
                    "new_level_label": res["level_label"],
                    "level_jump": res["level"] - baseline["level"],
                    "pred_delivery": round(res["delivery_effectiveness"], 4),
                    "delta_delivery": round(deliv_gain, 4),
                    "pred_performance": round(res["organizational_performance"], 4),
                    "delta_performance": round(perf_gain, 4),
                    "roi_per_unit_effort": round(perf_gain / total_effort, 4),
                    "recommended_action": f"{ACTION_TEMPLATES[d1]} | {ACTION_TEMPLATES[d2]}",
                }
            )

    rec_df = (
        pd.DataFrame(candidates)
        .sort_values(["delta_performance", "roi_per_unit_effort"], ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return {"baseline": baseline, "recommendations": rec_df}

