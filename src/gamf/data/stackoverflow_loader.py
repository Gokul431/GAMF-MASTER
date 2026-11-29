"""Chunked loader and mapper for Stack Overflow Survey results.csv & schema.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gamf.config import PROCESSED_DIR, SO_RESULTS_PATH, SO_SCHEMA_PATH

SO_SELECTED_COLS = [
    "ResponseId",
    "MainBranch",
    "Employment",
    "WorkExp",
    "YearsCode",
    "DevType",
    "OrgSize",
    "Industry",
    "RemoteWork",
    "Country",
    "ToolCountWork",
    "AISelect",
    "AISent",
    "AIAcc",
    "AIComplex",
    "AIAgents",
    "AIThreat",
    "ConvertedCompYearly",
    "JobSat",
]


def load_stackoverflow_schema(schema_path: Path = SO_SCHEMA_PATH) -> pd.DataFrame:
    """Load Stack Overflow schema.csv handling UTF-8 BOM gracefully."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Stack Overflow schema not found at {schema_path}")
    df = pd.read_csv(schema_path, encoding="utf-8-sig")
    df.columns = [c.strip().strip('"') for c in df.columns]
    return df


def load_stackoverflow_ai_summary(
    results_path: Path = SO_RESULTS_PATH,
    schema_path: Path = SO_SCHEMA_PATH,
    output_path: Path | None = None,
    chunksize: int = 10_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream Stack Overflow results.csv in chunks, extract GAMF-relevant AI/org features, and persist."""
    if not results_path.exists():
        raise FileNotFoundError(f"Stack Overflow results not found at {results_path}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (PROCESSED_DIR / "stackoverflow_ai_summary.parquet")

    schema_df = load_stackoverflow_schema(schema_path)
    header_cols = pd.read_csv(results_path, nrows=0, encoding="utf-8-sig").columns.tolist()
    available_cols = [c for c in SO_SELECTED_COLS if c in header_cols]

    chunks: list[pd.DataFrame] = []
    total_rows = 0
    for chunk in pd.read_csv(
        results_path,
        usecols=available_cols,
        chunksize=chunksize,
        encoding="utf-8-sig",
        low_memory=False,
    ):
        total_rows += len(chunk)
        for num_col in ("WorkExp", "YearsCode", "ToolCountWork", "ConvertedCompYearly", "JobSat"):
            if num_col in chunk.columns:
                chunk[num_col] = pd.to_numeric(chunk[num_col], errors="coerce")

        # Encode standardized AI adoption flag without imputing missing values
        if "AISelect" in chunk.columns:
            ai_str = chunk["AISelect"].astype(str).str.lower()
            chunk["uses_ai_currently"] = np.where(
                chunk["AISelect"].isna(),
                np.nan,
                ai_str.str.contains("yes").astype(float),
            )
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    df.to_parquet(target, index=False)

    meta = {
        "source": str(results_path),
        "schema_questions": int(len(schema_df)),
        "raw_rows_streamed": int(total_rows),
        "columns_extracted": available_cols,
        "missing_rates": {c: round(float(df[c].isna().mean()), 4) for c in available_cols},
        "output_path": str(target),
    }
    return df, meta

