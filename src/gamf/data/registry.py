"""Unified dataset discovery and metadata registry for GAMF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gamf.config import (
    DATASET_DIR,
    KAGGLE_ADOPTION_PATH,
    PROJECT_ROOT,
    QUESTIONNAIRE_PATH,
    SCHEMAS_DIR,
    SO_RESULTS_PATH,
    SO_SCHEMA_PATH,
)


def build_dataset_registry(output_path: Path | None = None) -> dict[str, Any]:
    """Inspect expected GAMF datasets without loading multi-gigabyte files into memory."""
    SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (SCHEMAS_DIR / "dataset_registry.json")

    entries = {
        "primary_questionnaire_spec": QUESTIONNAIRE_PATH,
        "kaggle_ai_company_adoption": KAGGLE_ADOPTION_PATH,
        "stackoverflow_results": SO_RESULTS_PATH,
        "stackoverflow_schema": SO_SCHEMA_PATH,
        "gharchive_template": DATASET_DIR / "stackoverflow" / "gharchive.py",
        "aidev_dir": DATASET_DIR / "aidev",
        "devgpt_dir": DATASET_DIR / "devgpt",
        "jira_dir": DATASET_DIR / "jira",
        "inventory_report": PROJECT_ROOT / "DATASET_INVENTORY_2.md",
    }

    registry: dict[str, Any] = {}
    for name, path in entries.items():
        exists = path.exists()
        is_dir = path.is_dir() if exists else False
        size_bytes = path.stat().st_size if (exists and not is_dir) else 0
        registry[name] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "exists": exists,
            "is_directory": is_dir,
            "size_mb": round(size_bytes / (1024 * 1024), 3),
        }

    target.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry

