"""Questionnaire schema parsing, Likert scale validation, and missingness handling."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gamf.config import (
    ADOPTION_INFO_ITEMS,
    DELIVERY_EFFECTIVENESS_ITEMS,
    DEMOGRAPHIC_ITEMS,
    DIMENSIONS,
    DIMENSION_CSV_MAP,
    DIMENSION_LABELS,
    MATURITY_ITEMS,
    ORG_PERFORMANCE_ITEMS,
    QUESTIONNAIRE_PATH,
    SCHEMAS_DIR,
)

NA_TOKENS = {"Not sure / Not applicable", "Not sure", "N/A", "NA", "", "None"}


@dataclass(frozen=True)
class QuestionSpec:
    question_id: str
    section: str
    dimension_code: str | None
    dimension_name: str | None
    question_text: str
    response_type: str
    response_options: list[str]
    scale_description: str


def load_questionnaire_spec(path: Path = QUESTIONNAIRE_PATH) -> list[QuestionSpec]:
    """Load and validate the 54-question GAMF survey specification CSV."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected_cols = {
        "Question_ID",
        "Section",
        "Dimension",
        "Question",
        "Response_Type",
        "Response_Options",
        "Scale_Description",
    }
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Questionnaire CSV missing required columns: {sorted(missing)}")

    specs: list[QuestionSpec] = []
    for _, row in df.iterrows():
        raw_dim = row["Dimension"].strip()
        dim_code = DIMENSION_CSV_MAP.get(raw_dim) if raw_dim else None
        if raw_dim and dim_code is None:
            raise ValueError(f"Unrecognized dimension '{raw_dim}' in question {row['Question_ID']}")
        options = [opt.strip() for opt in row["Response_Options"].split(";") if opt.strip()]
        specs.append(
            QuestionSpec(
                question_id=row["Question_ID"].strip(),
                section=row["Section"].strip(),
                dimension_code=dim_code,
                dimension_name=DIMENSION_LABELS[dim_code] if dim_code else None,
                question_text=row["Question"].strip(),
                response_type=row["Response_Type"].strip(),
                response_options=options,
                scale_description=row["Scale_Description"].strip(),
            )
        )

    if len(specs) != 54:
        raise ValueError(f"Expected 54 questions in questionnaire spec, found {len(specs)}")
    return specs


def export_questionnaire_schema(output_path: Path | None = None) -> Path:
    """Export structured JSON schema metadata for the 54 questions and 7 dimensions."""
    SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (SCHEMAS_DIR / "questionnaire_schema.json")
    specs = load_questionnaire_spec()
    payload: dict[str, Any] = {
        "total_questions": len(specs),
        "dimensions": {
            code: {"label": DIMENSION_LABELS[code], "indicators": items}
            for code, items in DIMENSIONS.items()
        },
        "construct_groups": {
            "demographics": DEMOGRAPHIC_ITEMS,
            "maturity_indicators": MATURITY_ITEMS,
            "delivery_effectiveness": DELIVERY_EFFECTIVENESS_ITEMS,
            "organizational_performance": ORG_PERFORMANCE_ITEMS,
            "adoption_info": ADOPTION_INFO_ITEMS,
        },
        "questions": [asdict(s) for s in specs],
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def validate_and_clean_likert_responses(
    df: pd.DataFrame,
    likert_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate 5-point Likert columns (1-5) while separating 'Not sure / Not applicable'.

    Returns:
        cleaned_df: DataFrame with Likert columns cast to float64 in [1.0, 5.0] and NA tokens -> NaN.
        na_mask_df: Boolean DataFrame indicating explicit 'Not sure / Not applicable' or missing entries.
        report: Summary dictionary of missingness rates and out-of-range counts.
    """
    cols = likert_columns or (MATURITY_ITEMS + DELIVERY_EFFECTIVENESS_ITEMS + ORG_PERFORMANCE_ITEMS)
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Response DataFrame missing expected Likert columns: {missing_cols}")

    cleaned = df.copy()
    na_mask = pd.DataFrame(index=df.index)
    per_item_missing: dict[str, float] = {}

    for col in cols:
        series_str = cleaned[col].astype(str).str.strip()
        is_explicit_na = cleaned[col].isna() | series_str.isin(NA_TOKENS) | (series_str.str.lower() == "nan")
        na_mask[f"{col}_is_na"] = is_explicit_na

        numeric_vals = pd.to_numeric(cleaned[col].where(~is_explicit_na, np.nan), errors="coerce")
        invalid_mask = numeric_vals.notna() & (~numeric_vals.isin([1, 2, 3, 4, 5]))
        if invalid_mask.any():
            bad_vals = numeric_vals[invalid_mask].unique().tolist()
            raise ValueError(f"Column {col} contains out-of-range Likert values: {bad_vals}")

        cleaned[col] = numeric_vals.astype("float64")
        per_item_missing[col] = float(is_explicit_na.mean())

    report = {
        "n_rows": int(len(df)),
        "n_likert_items": len(cols),
        "overall_missing_rate": float(np.mean(list(per_item_missing.values()))),
        "per_item_missing_rate": per_item_missing,
    }
    return cleaned, na_mask, report


def compute_dimension_scores(
    cleaned_df: pd.DataFrame,
    min_valid_items: int = 2,
) -> pd.DataFrame:
    """Compute mean score per dimension D1-D7 and outcome composites without fabricating missingness."""
    out = pd.DataFrame(index=cleaned_df.index)
    for dim, items in DIMENSIONS.items():
        valid_counts = cleaned_df[items].notna().sum(axis=1)
        means = cleaned_df[items].mean(axis=1, skipna=True)
        out[dim] = means.where(valid_counts >= min_valid_items, np.nan)

    deliv_valid = cleaned_df[DELIVERY_EFFECTIVENESS_ITEMS].notna().sum(axis=1)
    out["delivery_effectiveness"] = cleaned_df[DELIVERY_EFFECTIVENESS_ITEMS].mean(axis=1, skipna=True).where(
        deliv_valid >= 3, np.nan
    )

    perf_valid = cleaned_df[ORG_PERFORMANCE_ITEMS].notna().sum(axis=1)
    out["organizational_performance"] = cleaned_df[ORG_PERFORMANCE_ITEMS].mean(axis=1, skipna=True).where(
        perf_valid >= 3, np.nan
    )
    return out

