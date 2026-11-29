#!/usr/bin/env python3
"""
Read-Only Dataset Discovery, Quality Audit, and GAMF Alignment Script.
Generates docs/dataset_inventory.md without modifying source files.
"""

import os
import json
import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime
from itertools import combinations
from typing import Dict, List, Any, Tuple, Optional

import pandas as pd
import numpy as np

# =====================================================================
# 1. CONFIGURATION: DIRECTORIES, GAMF DIMENSIONS & ALGORITHMS
# =====================================================================

# Folders audited (run from the repository root)
TARGET_DIRS = [
    "data/external/stackoverflow_2023",
    "data/external/stackoverflow_2024",
    "data/external/stackoverflow_2025",
]

OUTPUT_FILE = "docs/dataset_inventory.md"

# Customize keywords and required value types for the 7 GAMF Dimensions.
# Because of Rule 7 (do not trust names alone), a column only maps to a
# dimension if it contains non-null values and matches expected data types.
GAMF_DIMENSIONS = {
    "Dimension_1_Temporal_Continuity": {
        "keywords": ["date", "time", "timestamp", "created", "updated", "period", "year", "month"],
        "expected_types": ["datetime", "numeric", "string_date"],
    },
    "Dimension_2_Entity_Granularity": {
        "keywords": ["user_id", "emp_id", "person_id", "org_id", "company_id", "dept_id", "account_id", "client_id"],
        "expected_types": ["id", "string", "numeric"],
    },
    "Dimension_3_Behavioral_Activity": {
        "keywords": ["action", "event", "click", "login", "session", "activity", "status", "type", "interaction"],
        "expected_types": ["categorical", "string", "numeric"],
    },
    "Dimension_4_Performance_Metrics": {
        "keywords": ["score", "rating", "metric", "kpi", "revenue", "cost", "amount", "value", "duration", "latency"],
        "expected_types": ["numeric"],
    },
    "Dimension_5_Network_Relational": {
        "keywords": ["source", "target", "parent", "child", "manager", "peer", "sender", "receiver", "link"],
        "expected_types": ["id", "string", "numeric"],
    },
    "Dimension_6_Contextual_Attributes": {
        "keywords": ["location", "region", "country", "role", "category", "department", "industry", "segment", "tier"],
        "expected_types": ["categorical", "string"],
    },
    "Dimension_7_Governance_Compliance": {
        "keywords": ["audit", "flag", "risk", "compliance", "policy", "consent", "verified", "error", "exception"],
        "expected_types": ["boolean", "categorical", "numeric", "string"],
    },
}

# Customize the 5 Proposed Algorithms and their required GAMF dimensions + minimum criteria
PROPOSED_ALGORITHMS = {
    "Algorithm_1_TimeSeries_Forecasting": {
        "required_dimensions": ["Dimension_1_Temporal_Continuity", "Dimension_4_Performance_Metrics"],
        "min_rows": 50,
        "description": "Requires valid temporal ordering and continuous numeric targets.",
    },
    "Algorithm_2_Entity_Clustering": {
        "required_dimensions": ["Dimension_2_Entity_Granularity", "Dimension_4_Performance_Metrics", "Dimension_6_Contextual_Attributes"],
        "min_rows": 30,
        "description": "Requires entity identifiers alongside numeric and contextual features.",
    },
    "Algorithm_3_Graph_Topology_Analysis": {
        "required_dimensions": ["Dimension_2_Entity_Granularity", "Dimension_5_Network_Relational"],
        "min_rows": 20,
        "description": "Requires source/target or hierarchical relational linkages.",
    },
    "Algorithm_4_Behavioral_Sequence_Modeling": {
        "required_dimensions": ["Dimension_1_Temporal_Continuity", "Dimension_2_Entity_Granularity", "Dimension_3_Behavioral_Activity"],
        "min_rows": 100,
        "description": "Requires timestamped event logs tied to unique entities.",
    },
    "Algorithm_5_Anomaly_Risk_Detection": {
        "required_dimensions": ["Dimension_4_Performance_Metrics", "Dimension_7_Governance_Compliance"],
        "min_rows": 50,
        "description": "Requires quantitative metrics paired with risk/audit indicators or distributional variance.",
    },
}

# Heuristics for Individual vs. Organization Granularity (Rule 5)
INDIVIDUAL_INDICATORS = {
    "user_id", "userid", "employee_id", "emp_id", "person_id", "customer_id",
    "first_name", "last_name", "full_name", "email", "ssn", "dob", "birth_date",
    "gender", "age", "phone", "mobile", "student_id", "patient_id", "member_id"
}

ORGANIZATION_INDICATORS = {
    "org_id", "organization_id", "company_id", "firm_id", "enterprise_id",
    "company_name", "org_name", "ein", "tax_id", "duns", "ticker", "sic_code",
    "naics", "headcount", "employee_count", "annual_revenue", "department_id",
    "branch_id", "vendor_id", "supplier_id", "agency_id"
}

SUPPORTED_EXTENSIONS = {
    ".csv", ".tsv", ".txt", ".json", ".jsonl", ".parquet",
    ".xlsx", ".xls", ".feather", ".db", ".sqlite", ".sqlite3"
}


# =====================================================================
# 2. READ-ONLY FILE LOADERS
# =====================================================================

def load_datasets_from_file(filepath: Path) -> List[Tuple[str, Optional[pd.DataFrame], Optional[str]]]:
    """
    Loads one or more DataFrames from a file in strictly read-only mode.
    Returns a list of tuples: (dataset_identifier, DataFrame, error_message).
    Multi-sheet Excel files or multi-table SQLite DBs return multiple entries.
    """
    ext = filepath.suffix.lower()
    results = []

    try:
        if ext in [".csv", ".txt"]:
            # Attempt common encodings and delimiters without modifying file
            for enc in ["utf-8", "latin-1", "cp1252"]:
                try:
                    df = pd.read_csv(filepath, sep=None, engine="python", encoding=enc, on_bad_lines="skip")
                    results.append((str(filepath), df, None))
                    break
                except UnicodeDecodeError:
                    continue
            else:
                results.append((str(filepath), None, "Encoding decode failure"))

        elif ext == ".tsv":
            df = pd.read_csv(filepath, sep="\t", low_memory=False, on_bad_lines="skip")
            results.append((str(filepath), df, None))

        elif ext == ".parquet":
            df = pd.read_parquet(filepath)
            results.append((str(filepath), df, None))

        elif ext == ".feather":
            df = pd.read_feather(filepath)
            results.append((str(filepath), df, None))

        elif ext == ".jsonl":
            df = pd.read_json(filepath, lines=True)
            results.append((str(filepath), df, None))

        elif ext == ".json":
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                df = pd.json_normalize(raw)
                results.append((str(filepath), df, None))
            elif isinstance(raw, dict):
                # Check if dict of records or nested tables
                list_keys = [k for k, v in raw.items() if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict)]
                if list_keys:
                    for k in list_keys:
                        results.append((f"{filepath} [key:{k}]", pd.json_normalize(raw[k]), None))
                else:
                    df = pd.json_normalize(raw)
                    results.append((str(filepath), df, None))
            else:
                results.append((str(filepath), None, "Unsupported JSON root structure"))

        elif ext in [".xlsx", ".xls"]:
            xls = pd.ExcelFile(filepath)
            for sheet in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet)
                results.append((f"{filepath} [sheet:{sheet}]", df, None))

        elif ext in [".db", ".sqlite", ".sqlite3"]:
            # Open SQLite strictly in read-only URI mode (Rule 8)
            uri = f"file:{filepath.resolve()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row[0] for row in cursor.fetchall()]
            for table in tables:
                df = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
                results.append((f"{filepath} [table:{table}]", df, None))
            conn.close()

    except Exception as e:
        results.append((str(filepath), None, str(e)))

    return results


# =====================================================================
# 3. CONTENT VERIFICATION & SCHEMA INSPECTION
# =====================================================================

def infer_semantic_type(series: pd.Series) -> Tuple[str, Optional[Tuple[str, str]], List[str]]:
    """
    Inspects actual non-null values of a Series rather than relying on column name (Rule 7).
    Returns (semantic_type, (min_date, max_date) if temporal else None, quality_flags).
    """
    flags = []
    non_null = series.dropna()

    if len(non_null) == 0:
        return "empty", None, ["100% missing/null values"]

    # Convert unhashable types (like dicts/lists from JSON) to strings for inspection
    if non_null.apply(lambda x: isinstance(x, (dict, list))).any():
        return "complex_nested", None, ["Contains nested JSON/list objects requiring flattening"]

    if non_null.nunique() == 1 and len(non_null) > 1:
        flags.append(f"Zero variance (constant value: {repr(non_null.iloc[0])[:30]})")

    # 1. Check native datetime
    if pd.api.types.is_datetime64_any_dtype(non_null):
        return "datetime", (str(non_null.min()), str(non_null.max())), flags

    # 2. Check boolean
    if pd.api.types.is_bool_dtype(non_null):
        return "boolean", None, flags

    # 3. Check numeric
    if pd.api.types.is_numeric_dtype(non_null):
        # Check if numeric column is actually a Unix timestamp or Year
        min_v, max_v = non_null.min(), non_null.max()
        if 1970 <= min_v <= 2035 and 1970 <= max_v <= 2035 and pd.api.types.is_integer_dtype(non_null):
            return "datetime", (f"{int(min_v)}-01-01", f"{int(max_v)}-12-31"), flags
        if 1e9 <= min_v <= 2e9:  # Unix seconds
            dt_min = pd.to_datetime(min_v, unit="s", errors="coerce")
            dt_max = pd.to_datetime(max_v, unit="s", errors="coerce")
            return "datetime", (str(dt_min), str(dt_max)), flags
        return "numeric", None, flags

    # 4. Object / String inspection
    sample = non_null.astype(str).str.strip()
    sample_head = sample.head(500)

    # Check if string column is actually numeric disguised by dirty characters
    numeric_coerced = pd.to_numeric(sample_head.str.replace(",", "").str.replace("$", ""), errors="coerce")
    num_ratio = numeric_coerced.notna().mean()
    if num_ratio > 0.85:
        if num_ratio < 1.0:
            flags.append("Numeric values stored as strings with dirty characters/formatting")
        return "numeric", None, flags

    # Check if string column is parseable as dates
    # Avoid parsing pure short numbers as dates
    if sample_head.str.len().mean() >= 6:
        dt_coerced = pd.to_datetime(sample_head, errors="coerce", format="mixed", utc=True)
        dt_ratio = dt_coerced.notna().mean()
        if dt_ratio > 0.80:
            full_dt = pd.to_datetime(sample, errors="coerce", format="mixed", utc=True).dropna()
            if not full_dt.empty:
                min_dt, max_dt = full_dt.min(), full_dt.max()
                if min_dt.year < 1950 or max_dt.year > 2035:
                    flags.append(f"Implausible date range detected ({min_dt.date()} to {max_dt.date()})")
                return "string_date", (str(min_dt.date()), str(max_dt.date())), flags

    # Check ID vs Categorical vs Free Text
    unique_ratio = sample.nunique() / len(sample)
    if unique_ratio > 0.90 and len(sample) >= 20 and sample.str.len().mean() < 40:
        return "id", None, flags
    elif unique_ratio < 0.20 or sample.nunique() <= 25:
        return "categorical", None, flags

    return "string", None, flags


def classify_granularity(df: pd.DataFrame, col_summaries: List[Dict[str, Any]]) -> Tuple[str, str]:
    """
    Distinguishes Individual-level from Organization-level data (Rule 5)
    by checking both column names and cardinality/value patterns.
    """
    cols_lower = {str(c).lower().strip() for c in df.columns}

    ind_matches = [c for c in cols_lower if any(ind in c for ind in INDIVIDUAL_INDICATORS)]
    org_matches = [c for c in cols_lower if any(org in c for org in ORGANIZATION_INDICATORS)]

    # Verify that matched columns actually contain data (Rule 7)
    non_empty_cols = {c["name"].lower().strip() for c in col_summaries if c["semantic_type"] != "empty"}
    valid_ind = [c for c in ind_matches if c in non_empty_cols]
    valid_org = [c for c in org_matches if c in non_empty_cols]

    # Secondary check: scan string values for "@"(emails) vs "Inc./LLC/Corp/Ltd"
    email_detected = False
    corp_suffix_detected = False
    for c in col_summaries:
        if c["semantic_type"] in ["string", "id", "categorical"]:
            s = df[c["name"]].dropna().astype(str).head(200)
            if s.str.contains(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", regex=True).mean() > 0.5:
                email_detected = True
            if s.str.contains(r"\b(inc|llc|ltd|corp|corporation|gmbh|plc|co)\b", case=False, regex=True).mean() > 0.3:
                corp_suffix_detected = True

    if email_detected and "email_pattern" not in valid_ind:
        valid_ind.append("verified_email_values")
    if corp_suffix_detected and "corp_name_pattern" not in valid_org:
        valid_org.append("verified_corporate_entity_values")

    if valid_ind and not valid_org:
        return "Individual-Level", f"Verified individual attributes/identifiers: {', '.join(valid_ind)}"
    elif valid_org and not valid_ind:
        return "Organization-Level", f"Verified organizational attributes/identifiers: {', '.join(valid_org)}"
    elif valid_ind and valid_org:
        # Compare cardinality of primary individual vs org keys to see which is the row grain
        return "Mixed / Hierarchical (Individual within Organization)", (
            f"Contains both individual ({', '.join(valid_ind)}) and organizational ({', '.join(valid_org)}) fields."
        )
    else:
        return "Unclassified / Aggregated / System-Level", "No explicit individual or organizational identifiers verified."


def evaluate_gamf_and_algorithms(
    row_count: int, col_summaries: List[Dict[str, Any]]
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]], List[str]]:
    """
    Evaluates actual dataset contributions to the 7 GAMF dimensions and 5 algorithms (Rule 3 & Rule 6),
    and detects deceptive column names (Rule 7).
    """
    dimension_mapping: Dict[str, List[str]] = {dim: [] for dim in GAMF_DIMENSIONS}
    deceptive_columns: List[str] = []

    for col in col_summaries:
        col_name_lower = col["name"].lower()
        sem_type = col["semantic_type"]

        for dim_name, rules in GAMF_DIMENSIONS.items():
            keyword_hit = any(kw in col_name_lower for kw in rules["keywords"])
            if keyword_hit:
                if sem_type == "empty":
                    deceptive_columns.append(
                        f"`{col['name']}` suggests **{dim_name}**, but is 100% null/empty."
                    )
                elif "Zero variance" in " ".join(col["flags"]):
                    deceptive_columns.append(
                        f"`{col['name']}` suggests **{dim_name}**, but contains a constant value with zero variance."
                    )
                elif sem_type in rules["expected_types"]:
                    dimension_mapping[dim_name].append(f"`{col['name']}` ({sem_type})")
                else:
                    deceptive_columns.append(
                        f"`{col['name']}` name implies **{dim_name}**, but actual content type is `{sem_type}` (expected {rules['expected_types']})."
                    )

    # Evaluate the 5 Proposed Algorithms
    algo_evaluation = {}
    for algo_name, reqs in PROPOSED_ALGORITHMS.items():
        missing_dims = [d for d in reqs["required_dimensions"] if not dimension_mapping.get(d)]
        insufficient_rows = row_count < reqs["min_rows"]

        can_support_independently = (len(missing_dims) == 0) and (not insufficient_rows)
        reasons = []
        if missing_dims:
            reasons.append(f"Missing verified dimensions: {', '.join(missing_dims)}")
        if insufficient_rows:
            reasons.append(f"Insufficient records ({row_count} < {reqs['min_rows']} minimum)")

        algo_evaluation[algo_name] = {
            "independent_support": can_support_independently,
            "limitations": "; ".join(reasons) if reasons else "Meets independent baseline requirements",
        }

    return dimension_mapping, algo_evaluation, deceptive_columns


def analyze_single_dataset(dataset_id: str, folder_root: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Runs full diagnostic profile on a loaded DataFrame."""
    row_count, col_count = df.shape

    # Safe duplicate check (handles unhashable dict/list cells)
    try:
        dup_rows = int(df.duplicated().sum())
    except TypeError:
        dup_rows = int(df.astype(str).duplicated().sum())

    total_cells = row_count * col_count
    total_missing = int(df.isna().sum().sum())
    missing_pct = round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0

    col_summaries = []
    date_ranges = []
    quality_issues = []
    preprocessing_steps = []

    if row_count == 0:
        quality_issues.append("Dataset contains 0 records (header-only or empty table).")
    if dup_rows > 0:
        dup_pct = round((dup_rows / row_count) * 100, 2)
        quality_issues.append(f"Contains {dup_rows} exact duplicate rows ({dup_pct}%).")
        preprocessing_steps.append("Deduplicate exact record matches prior to joins or training.")

    for col in df.columns:
        series = df[col]
        null_cnt = int(series.isna().sum())
        null_pct = round((null_cnt / row_count) * 100, 2) if row_count > 0 else 0.0

        try:
            nunique = int(series.nunique(dropna=True))
        except TypeError:
            nunique = int(series.astype(str).nunique(dropna=True))

        sem_type, dt_range, col_flags = infer_semantic_type(series)

        if dt_range:
            date_ranges.append((str(col), dt_range[0], dt_range[1]))

        if null_pct == 100.0:
            preprocessing_steps.append(f"Drop completely empty column `{col}`.")
        elif null_pct > 40.0:
            quality_issues.append(f"High missingness in `{col}` ({null_pct}%).")
            preprocessing_steps.append(f"Evaluate imputation or missingness indicator for `{col}` ({null_pct}% null).")

        for flag in col_flags:
            quality_issues.append(f"Column `{col}`: {flag}")
            if "dirty characters" in flag:
                preprocessing_steps.append(f"Strip currency/formatting symbols and cast `{col}` to float.")
            if "Zero variance" in flag:
                preprocessing_steps.append(f"Drop zero-variance column `{col}`.")

        col_summaries.append({
            "name": str(col),
            "dtype": str(series.dtype),
            "semantic_type": sem_type,
            "null_count": null_cnt,
            "null_pct": null_pct,
            "nunique": nunique,
            "flags": col_flags,
        })

    granularity_label, granularity_evidence = classify_granularity(df, col_summaries)
    gamf_map, algo_eval, deceptive_cols = evaluate_gamf_and_algorithms(row_count, col_summaries)

    if deceptive_cols:
        quality_issues.extend([f"Name-Content Mismatch (Rule 7): { msg }" for msg in deceptive_cols])

    # Compute schema signature and sample content hash for overlap detection
    normalized_cols = frozenset(str(c).lower().strip() for c in df.columns)
    try:
        sample_hash = hashlib.md5(
            pd.util.hash_pandas_object(df.head(100).astype(str), index=False).values
        ).hexdigest() if row_count > 0 else "empty"
    except Exception:
        sample_hash = "unhashable"

    return {
        "dataset_id": dataset_id,
        "folder_root": folder_root,
        "row_count": row_count,
        "col_count": col_count,
        "duplicate_rows": dup_rows,
        "missing_cells": total_missing,
        "missing_pct": missing_pct,
        "date_ranges": date_ranges,
        "granularity": granularity_label,
        "granularity_evidence": granularity_evidence,
        "columns": col_summaries,
        "gamf_contributions": gamf_map,
        "algorithm_support": algo_eval,
        "quality_issues": quality_issues,
        "preprocessing_steps": list(dict.fromkeys(preprocessing_steps)),  # preserve order, deduplicate
        "normalized_cols": normalized_cols,
        "sample_hash": sample_hash,
    }


# =====================================================================
# 4. CROSS-DATASET OVERLAP DETECTION
# =====================================================================

def detect_dataset_overlaps(profiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Identifies exact duplicates, schema clones, and high-Jaccard column overlaps
    across all inspected datasets (Rule 4).
    """
    overlaps = []
    for a, b in combinations(profiles, 2):
        cols_a, cols_b = a["normalized_cols"], b["normalized_cols"]
        if not cols_a or not cols_b:
            continue

        intersection = cols_a.intersection(cols_b)
        union = cols_a.union(cols_b)
        jaccard = len(intersection) / len(union) if union else 0.0

        overlap_type = None
        if a["sample_hash"] == b["sample_hash"] and a["sample_hash"] not in ("empty", "unhashable"):
            overlap_type = "Exact Content & Schema Duplicate"
        elif jaccard == 1.0:
            overlap_type = "Identical Schema (Potential Partition / Version Split)"
        elif jaccard >= 0.50:
            overlap_type = f"High Schema Overlap (Jaccard={jaccard:.2f})"
        elif len(intersection) >= 2:
            # Check if shared columns include join keys
            shared_keys = [c for c in intersection if "id" in c or "key" in c or "code" in c]
            if shared_keys:
                overlap_type = f"Joinable Entity Keys ({', '.join(shared_keys[:5])})"

        if overlap_type:
            overlaps.append({
                "dataset_a": a["dataset_id"],
                "dataset_b": b["dataset_id"],
                "relationship": overlap_type,
                "shared_col_count": len(intersection),
                "jaccard": round(jaccard, 2),
                "shared_columns_sample": sorted(list(intersection))[:8],
            })
    return overlaps


# =====================================================================
# 5. MARKDOWN REPORT GENERATOR
# =====================================================================

def generate_markdown_report(
    folder_trees: Dict[str, List[str]],
    profiles: List[Dict[str, Any]],
    load_errors: List[Tuple[str, str]],
    overlaps: List[Dict[str, Any]],
    output_path: str,
) -> None:
    """Writes the comprehensive DATASET_INVENTORY.md report (Rule 9)."""
    lines = []
    lines.append("# Dataset Inventory, Quality Audit, and GAMF Alignment Report")
    lines.append(f"\n*Generated (Read-Only Audit): {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")

    # 1. Executive Summary & Directory Structure
    lines.append("## 1. Directory Structure & Format Inventory")
    lines.append(f"- **Total Datasets Inspected:** {len(profiles)}")
    lines.append(f"- **Unreadable / Corrupted Files:** {len(load_errors)}\n")

    for root_dir, files in folder_trees.items():
        lines.append(f"### Directory: `{root_dir}`")
        if not files:
            lines.append("- *No supported dataset files found or directory missing.*")
        else:
            for f in files:
                lines.append(f"- `{f}`")
        lines.append("")

    if load_errors:
        lines.append("### Unreadable / Skipped Files")
        for path, err in load_errors:
            lines.append(f"- `{path}`: {err}")
        lines.append("")

    # 2. High-Level Overview Table
    lines.append("## 2. Dataset Overview & Granularity Summary")
    lines.append("| Dataset | Rows | Cols | Missing % | Duplicate Rows | Date Range(s) | Entity Granularity |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- | :--- |")
    for p in profiles:
        dt_str = "; ".join([f"{col}: {mn} to {mx}" for col, mn, mx in p["date_ranges"]]) if p["date_ranges"] else "None verified"
        lines.append(
            f"| `{p['dataset_id']}` | {p['row_count']} | {p['col_count']} | {p['missing_pct']}% | "
            f"{p['duplicate_rows']} | {dt_str} | {p['granularity']} |"
        )
    lines.append("")

    # 3. GAMF 7 Dimensions Matrix
    lines.append("## 3. Contributions to the Seven GAMF Dimensions")
    lines.append("*Note: Columns are mapped only after verifying non-null empirical values match expected semantic types (Rule 7).*")
    for dim in GAMF_DIMENSIONS:
        lines.append(f"### {dim}")
        contributing = [(p["dataset_id"], p["gamf_contributions"][dim]) for p in profiles if p["gamf_contributions"][dim]]
        if not contributing:
            lines.append("- **Gap Alert:** No dataset provides verified columns for this dimension.")
        else:
            for ds_id, cols in contributing:
                lines.append(f"- `{ds_id}`: {', '.join(cols)}")
        lines.append("")

    # 4. Five Proposed Algorithms Support & Objective Limitations (Rule 3 & Rule 6)
    lines.append("## 4. Algorithm Readiness & Datasets Insufficient for Standalone Objectives")
    lines.append("| Dataset | " + " | ".join(PROPOSED_ALGORITHMS.keys()) + " |")
    lines.append("| :--- | " + " | ".join([":---:" for _ in PROPOSED_ALGORITHMS]) + " |")
    for p in profiles:
        statuses = [
            "PASS" if p["algorithm_support"][algo]["independent_support"] else "INSUFFICIENT"
            for algo in PROPOSED_ALGORITHMS
        ]
        lines.append(f"| `{p['dataset_id']}` | " + " | ".join(statuses) + " |")
    lines.append("")

    lines.append("### Detailed Standalone Limitations (Rule 6)")
    for p in profiles:
        insufficient = {
            k: v["limitations"]
            for k, v in p["algorithm_support"].items()
            if not v["independent_support"]
        }
        if insufficient:
            lines.append(f"#### `{p['dataset_id']}`")
            for algo, reason in insufficient.items():
                lines.append(f"- **{algo}**: Cannot independently support ({reason}).")
            lines.append("")

    # 5. Overlapping Datasets & Linkage Map (Rule 4)
    lines.append("## 5. Overlapping Datasets, Duplicates & Schema Linkages")
    if not overlaps:
        lines.append("- No significant schema overlaps or duplicate datasets detected across directories.")
    else:
        lines.append("| Dataset A | Dataset B | Relationship | Jaccard | Shared Columns (Sample) |")
        lines.append("| :--- | :--- | :--- | :---: | :--- |")
        for ov in overlaps:
            sample_cols = ", ".join([f"`{c}`" for c in ov["shared_columns_sample"]])
            lines.append(
                f"| `{ov['dataset_a']}` | `{ov['dataset_b']}` | {ov['relationship']} | "
                f"{ov['jaccard']} | {sample_cols} |"
            )
    lines.append("")

    # 6. Deep-Dive Per-Dataset Schema, Quality Problems & Preprocessing Recommendations
    lines.append("## 6. Per-Dataset Schema, Data-Quality Audit & Preprocessing Plan")
    for p in profiles:
        lines.append(f"### Dataset: `{p['dataset_id']}`")
        lines.append(f"- **Source Directory:** `{p['folder_root']}`")
        lines.append(f"- **Records:** {p['row_count']} | **Columns:** {p['col_count']} | **Missing Cells:** {p['missing_cells']} ({p['missing_pct']}%)")
        lines.append(f"- **Granularity Classification:** **{p['granularity']}** ({p['granularity_evidence']})")

        lines.append("\n**Data-Quality Findings & Name-vs-Content Discrepancies:**")
        if not p["quality_issues"]:
            lines.append("- No critical anomalies or deceptive column names detected.")
        else:
            for issue in p["quality_issues"]:
                lines.append(f"- {issue}")

        lines.append("\n**Recommended Preprocessing Steps:**")
        if not p["preprocessing_steps"]:
            lines.append("- Standard type validation and schema enforcement.")
        else:
            for step in p["preprocessing_steps"]:
                lines.append(f"- {step}")

        lines.append("\n**Column Schema & Empirical Verification:**\n")
        lines.append("| Column Name | Pandas Dtype | Verified Semantic Type | Missing % | Unique Values | Verification Flags |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for c in p["columns"]:
            flag_str = "; ".join(c["flags"]) if c["flags"] else "OK"
            lines.append(
                f"| `{c['name']}` | `{c['dtype']}` | `{c['semantic_type']}` | "
                f"{c['null_pct']}% | {c['nunique']} | {flag_str} |"
            )
        lines.append("\n---\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =====================================================================
# 6. MAIN EXECUTION
# =====================================================================

def main():
    folder_trees: Dict[str, List[str]] = {}
    profiles: List[Dict[str, Any]] = []
    load_errors: List[Tuple[str, str]] = []

    for folder in TARGET_DIRS:
        root_path = Path(folder)
        folder_trees[folder] = []

        if not root_path.exists():
            load_errors.append((folder, "Directory does not exist"))
            continue

        for dirpath, _, filenames in os.walk(root_path):
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() in SUPPORTED_EXTENSIONS:
                    rel_path = str(fpath.relative_to(root_path))
                    folder_trees[folder].append(f"{rel_path} ({fpath.suffix.lower()})")

                    loaded_items = load_datasets_from_file(fpath)
                    for ds_id, df, err in loaded_items:
                        if err or df is None:
                            load_errors.append((ds_id, err or "Unknown load error"))
                        else:
                            profile = analyze_single_dataset(ds_id, folder, df)
                            profiles.append(profile)

    overlaps = detect_dataset_overlaps(profiles)
    generate_markdown_report(folder_trees, profiles, load_errors, overlaps, OUTPUT_FILE)
    print(f"Audit complete. Inspected {len(profiles)} dataset(s). Report written to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()