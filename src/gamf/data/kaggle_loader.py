"""Chunked loader and firm-level preprocessor for data/external/kaggle/ai_company_adoption.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from gamf.config import KAGGLE_ADOPTION_PATH, PROCESSED_DIR

KAGGLE_USE_COLS = [
    "response_id",
    "company_id",
    "survey_year",
    "quarter",
    "country",
    "region",
    "industry",
    "company_size",
    "num_employees",
    "annual_revenue_usd_millions",
    "ai_adoption_rate",
    "ai_adoption_stage",
    "years_using_ai",
    "num_ai_tools_used",
    "ai_training_hours",
    "ai_budget_percentage",
    "ai_maturity_score",
    "ai_failure_rate",
    "regulatory_compliance_score",
    "ai_risk_management_score",
    "ai_ethics_committee",
    "employee_satisfaction_score",
    "task_automation_rate",
    "time_saved_per_week",
    "productivity_change_percent",
    "revenue_growth_percent",
    "cost_reduction_percent",
    "innovation_score",
    "customer_satisfaction",
]


def load_kaggle_firm_panel(
    source_path: Path = KAGGLE_ADOPTION_PATH,
    output_path: Path | None = None,
    chunksize: int = 25_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream ai_company_adoption.csv in chunks and aggregate to company-year panel."""
    if not source_path.exists():
        raise FileNotFoundError(f"Kaggle dataset not found at {source_path}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (PROCESSED_DIR / "kaggle_firm_panel.parquet")

    chunks: list[pd.DataFrame] = []
    total_rows = 0
    for chunk in pd.read_csv(source_path, usecols=KAGGLE_USE_COLS, chunksize=chunksize):
        total_rows += len(chunk)
        chunk["has_ethics_committee"] = (chunk["ai_ethics_committee"].astype(str).str.lower() == "yes").astype(float)
        chunks.append(chunk)

    raw_df = pd.concat(chunks, ignore_index=True)

    panel = (
        raw_df.groupby(["company_id", "survey_year"], as_index=False)
        .agg(
            country=("country", "first"),
            region=("region", "first"),
            industry=("industry", "first"),
            company_size=("company_size", "first"),
            num_employees=("num_employees", "mean"),
            annual_revenue_usd_millions=("annual_revenue_usd_millions", "mean"),
            ai_adoption_rate=("ai_adoption_rate", "mean"),
            years_using_ai=("years_using_ai", "mean"),
            num_ai_tools_used=("num_ai_tools_used", "mean"),
            ai_training_hours=("ai_training_hours", "mean"),
            ai_budget_percentage=("ai_budget_percentage", "mean"),
            ai_maturity_score=("ai_maturity_score", "mean"),
            ai_failure_rate=("ai_failure_rate", "mean"),
            regulatory_compliance_score=("regulatory_compliance_score", "mean"),
            ai_risk_management_score=("ai_risk_management_score", "mean"),
            has_ethics_committee=("has_ethics_committee", "mean"),
            employee_satisfaction_score=("employee_satisfaction_score", "mean"),
            task_automation_rate=("task_automation_rate", "mean"),
            time_saved_per_week=("time_saved_per_week", "mean"),
            productivity_change_percent=("productivity_change_percent", "mean"),
            revenue_growth_percent=("revenue_growth_percent", "mean"),
            cost_reduction_percent=("cost_reduction_percent", "mean"),
            innovation_score=("innovation_score", "mean"),
            customer_satisfaction=("customer_satisfaction", "mean"),
            observations_in_year=("response_id", "count"),
        )
        .sort_values(["company_id", "survey_year"])
        .reset_index(drop=True)
    )

    panel.to_parquet(target, index=False)
    meta = {
        "source": str(source_path),
        "raw_rows_streamed": int(total_rows),
        "panel_rows": int(len(panel)),
        "unique_companies": int(panel["company_id"].nunique()),
        "year_range": [int(panel["survey_year"].min()), int(panel["survey_year"].max())],
        "output_path": str(target),
    }
    return panel, meta

