"""Phase 2: Reproducible synthetic primary survey dataset generator (strictly for pipeline testing)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gamf.config import (
    ADOPTION_INFO_ITEMS,
    DELIVERY_EFFECTIVENESS_ITEMS,
    DEMOGRAPHIC_ITEMS,
    DIMENSIONS,
    MATURITY_ITEMS,
    ORG_PERFORMANCE_ITEMS,
    PROCESSED_DIR,
    RANDOM_SEED,
)
from gamf.schema import (
    compute_dimension_scores,
    load_questionnaire_spec,
    validate_and_clean_likert_responses,
)


def _likert_from_latent(latent: np.ndarray, rng: np.random.Generator, noise_sd: float = 0.55) -> np.ndarray:
    """Convert continuous latent scores (~1..5) into valid 5-point integer Likert ratings."""
    noisy = latent + rng.normal(0.0, noise_sd, size=latent.shape)
    return np.clip(np.rint(noisy), 1, 5).astype(int)


def generate_synthetic_survey(
    n_firms: int = 150,
    respondents_per_firm: int = 4,
    na_rate: float = 0.04,
    seed: int = RANDOM_SEED,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate reproducible synthetic survey data aligned to the 54-question GAMF specification.

    Produces both respondent-level (~600 rows) and firm-level (150 rows) datasets so grouped
    cross-validation (GroupKFold by firm_id) and psychometric/SEM analyses have realistic structure.
    """
    if n_firms < 100:
        raise ValueError("Research pipeline requires at least 100 fictional organizations.")

    rng = np.random.default_rng(seed)
    specs = {s.question_id: s for s in load_questionnaire_spec()}

    # Latent firm archetypes across 5 maturity strata to ensure realistic multi-modal separation
    strata = rng.choice([1, 2, 3, 4, 5], size=n_firms, p=[0.18, 0.24, 0.26, 0.20, 0.12])
    strata_centers = np.array([1.55, 2.35, 3.10, 3.90, 4.55])
    firm_base_maturity = strata_centers[strata - 1] + rng.normal(0.0, 0.22, size=n_firms)

    # Dimension-specific latent scores (N_firms x 7) with realistic cross-dimension correlation
    dim_offsets = rng.normal(0.0, 0.35, size=(n_firms, 7))
    # Give D2 (Tooling) and D5 (SDLC) slightly higher early adoption; D6 (Governance) and D7 (Value) lag slightly
    dim_bias = np.array([0.05, 0.20, -0.05, 0.00, 0.15, -0.15, -0.20])
    firm_dim_latent = np.clip(firm_base_maturity[:, None] + dim_offsets + dim_bias[None, :], 1.0, 5.0)

    # Firm-level contextual attributes (Q04, Q05, Q06, Q49-Q54)
    q04_opts = specs["Q04"].response_options
    q05_opts = specs["Q05"].response_options
    q06_opts = specs["Q06"].response_options
    q49_opts = specs["Q49"].response_options
    q50_opts = [o for o in specs["Q50"].response_options if o != "Not currently using Generative AI"]
    q51_opts = specs["Q51"].response_options
    q52_opts = specs["Q52"].response_options
    q53_opts = specs["Q53"].response_options
    q54_opts = specs["Q54"].response_options

    q01_opts = specs["Q01"].response_options
    q02_opts = specs["Q02"].response_options
    q03_opts = specs["Q03"].response_options

    # Structural relationships for outcomes:
    # Delivery Effectiveness driven by D2, D3, D4, D5 + moderation by D6 (Governance)
    d1, d2, d3, d4, d5, d6, d7 = [firm_dim_latent[:, j] for j in range(7)]
    maturity_mean = firm_dim_latent.mean(axis=1)
    gov_mod = (d6 - 3.0) * (maturity_mean - 3.0) * 0.12
    firm_deliv_latent = np.clip(
        0.55 + 0.14 * d1 + 0.22 * d2 + 0.18 * d3 + 0.16 * d4 + 0.24 * d5 + 0.08 * d6 + gov_mod + rng.normal(0, 0.20, n_firms),
        1.0,
        5.0,
    )
    # Organizational Performance mediated by Delivery Effectiveness + direct effects from D1, D6, D7
    firm_perf_latent = np.clip(
        0.40 + 0.48 * firm_deliv_latent + 0.16 * d1 + 0.12 * d6 + 0.18 * d7 + rng.normal(0, 0.20, n_firms),
        1.0,
        5.0,
    )

    records: list[dict[str, Any]] = []
    resp_counter = 1
    for f_idx in range(n_firms):
        firm_id = f"FIRM_{f_idx + 1:03d}"
        s_level = int(strata[f_idx])
        org_size = q04_opts[int(np.clip(rng.integers(0, len(q04_opts)), 0, len(q04_opts) - 1))]
        org_type = q05_opts[int(rng.integers(0, len(q05_opts)))]
        org_domain = q06_opts[int(rng.integers(0, len(q06_opts)))]

        dur_idx = int(np.clip(s_level - 1 + rng.integers(-1, 2), 0, len(q49_opts) - 1))
        tools_picked = rng.choice(q50_opts, size=int(np.clip(s_level, 1, 4)), replace=False).tolist()
        dev_pct_idx = int(np.clip(s_level, 0, len(q51_opts) - 2))
        freq_idx = int(np.clip(s_level - 1, 0, len(q52_opts) - 1))
        barrier = q53_opts[int(rng.integers(0, len(q53_opts)))]
        gov_team = "Yes" if d6[f_idx] >= 3.5 else ("Planned" if d6[f_idx] >= 2.5 else "No")

        for r_idx in range(respondents_per_firm):
            row: dict[str, Any] = {
                "response_id": f"RESP_{resp_counter:04d}",
                "firm_id": firm_id,
                "true_latent_stratum": s_level,
                "is_synthetic": True,
                "Q01": q01_opts[int(rng.integers(0, len(q01_opts)))],
                "Q02": q02_opts[int(rng.integers(0, len(q02_opts)))],
                "Q03": q03_opts[int(rng.integers(0, len(q03_opts)))],
                "Q04": org_size,
                "Q05": org_type,
                "Q06": org_domain,
            }
            resp_counter += 1

            # 30 maturity indicators across D1..D7
            for d_idx, (dim_code, q_ids) in enumerate(DIMENSIONS.items()):
                vals = _likert_from_latent(
                    np.full(len(q_ids), firm_dim_latent[f_idx, d_idx]),
                    rng=rng,
                    noise_sd=0.48,
                )
                for q_id, val in zip(q_ids, vals):
                    if rng.random() < na_rate:
                        row[q_id] = "Not sure / Not applicable"
                    else:
                        row[q_id] = int(val)

            # 6 Delivery Effectiveness items (Q37-Q42)
            deliv_vals = _likert_from_latent(np.full(6, firm_deliv_latent[f_idx]), rng=rng, noise_sd=0.45)
            for q_id, val in zip(DELIVERY_EFFECTIVENESS_ITEMS, deliv_vals):
                row[q_id] = int(val)

            # 6 Organizational Performance items (Q43-Q48)
            perf_vals = _likert_from_latent(np.full(6, firm_perf_latent[f_idx]), rng=rng, noise_sd=0.45)
            for q_id, val in zip(ORG_PERFORMANCE_ITEMS, perf_vals):
                row[q_id] = int(val)

            # Adoption info (Q49-Q54)
            row["Q49"] = q49_opts[dur_idx]
            row["Q50"] = "; ".join(tools_picked)
            row["Q51"] = q51_opts[dev_pct_idx]
            row["Q52"] = q52_opts[freq_idx]
            row["Q53"] = barrier
            row["Q54"] = gov_team

            records.append(row)

    raw_df = pd.DataFrame(records)
    cleaned_df, na_mask_df, validation_report = validate_and_clean_likert_responses(raw_df)
    # Attach explicit missingness masks and preserve raw text copy separately
    dim_scores_resp = compute_dimension_scores(cleaned_df)
    cleaned_with_scores = pd.concat([cleaned_df, dim_scores_resp, na_mask_df], axis=1)

    # Aggregate to firm-level (imputing rare item-level NaN only via firm peer mean across respondents)
    all_numeric_items = MATURITY_ITEMS + DELIVERY_EFFECTIVENESS_ITEMS + ORG_PERFORMANCE_ITEMS
    firm_item_means = cleaned_df.groupby("firm_id", as_index=False)[all_numeric_items].mean()
    # If all respondents for a firm answered "Not sure / Not applicable" on an item, fill with dimension peer mean
    for dim_code, q_ids in DIMENSIONS.items():
        row_dim_mean = firm_item_means[q_ids].mean(axis=1)
        for q_id in q_ids:
            firm_item_means[q_id] = firm_item_means[q_id].fillna(row_dim_mean).fillna(firm_item_means[q_id].median())

    firm_context = (
        cleaned_df.groupby("firm_id", as_index=False)
        .agg(
            true_latent_stratum=("true_latent_stratum", "first"),
            respondent_count=("response_id", "count"),
            Q04=("Q04", "first"),
            Q05=("Q05", "first"),
            Q06=("Q06", "first"),
            Q49=("Q49", "first"),
            Q50=("Q50", "first"),
            Q51=("Q51", "first"),
            Q52=("Q52", "first"),
            Q53=("Q53", "first"),
            Q54=("Q54", "first"),
        )
    )
    firm_df = firm_context.merge(firm_item_means, on="firm_id", how="inner")
    firm_dim_scores = compute_dimension_scores(firm_df)
    firm_df = pd.concat([firm_df, firm_dim_scores], axis=1)
    firm_df["is_synthetic"] = True

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(PROCESSED_DIR / "synthetic_survey_raw.csv", index=False)
        cleaned_with_scores.to_parquet(PROCESSED_DIR / "synthetic_survey_responses.parquet", index=False)
        firm_df.to_parquet(PROCESSED_DIR / "synthetic_firm_level.parquet", index=False)

    summary = {
        "n_firms": int(firm_df["firm_id"].nunique()),
        "n_respondents": int(len(raw_df)),
        "likert_validation": validation_report,
        "dimension_means": {d: round(float(firm_df[d].mean()), 3) for d in DIMENSIONS},
    }
    return cleaned_with_scores, firm_df, summary

