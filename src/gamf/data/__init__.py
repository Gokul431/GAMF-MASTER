"""Chunked, token-efficient data loaders and registry for GAMF."""

from gamf.data.kaggle_loader import load_kaggle_firm_panel
from gamf.data.registry import build_dataset_registry
from gamf.data.repo_panels import (
    load_aidev_panel,
    load_devgpt_panel,
    load_gharchive_events,
    load_jira_panel,
    prepare_did_repository_panel,
)
from gamf.data.stackoverflow_loader import load_stackoverflow_ai_summary
from gamf.data.synthetic import generate_synthetic_survey

__all__ = [
    "build_dataset_registry",
    "generate_synthetic_survey",
    "load_aidev_panel",
    "load_devgpt_panel",
    "load_gharchive_events",
    "load_jira_panel",
    "load_kaggle_firm_panel",
    "load_stackoverflow_ai_summary",
    "prepare_did_repository_panel",
]

