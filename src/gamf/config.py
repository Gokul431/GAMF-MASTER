"""Global configuration, reproducibility seeds, paths, and construct definitions for GAMF."""

from __future__ import annotations

from pathlib import Path

RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATASET_DIR: Path = PROJECT_ROOT / "data" / "external"
DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SCHEMAS_DIR: Path = DATA_DIR / "schemas"
MODELS_DIR: Path = PROJECT_ROOT / "models"
# Outputs of the original Phase 1-8 notebooks/app run on SYNTHETIC data; kept apart from outputs/
REPORTS_DIR: Path = PROJECT_ROOT / "tests" / "outputs_SYNTHETIC" / "legacy_reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

QUESTIONNAIRE_PATH: Path = PROJECT_ROOT / "instruments" / "gamf_questionnaire" / "GAMF_Company_Survey_Questionnaire.csv"
KAGGLE_ADOPTION_PATH: Path = DATASET_DIR / "kaggle" / "ai_company_adoption.csv"
SO_RESULTS_PATH: Path = DATASET_DIR / "stackoverflow" / "results.csv"
SO_SCHEMA_PATH: Path = DATASET_DIR / "stackoverflow" / "schema.csv"

# Seven GAMF maturity dimensions and their 30 questionnaire indicators (Q07-Q36)
DIMENSIONS: dict[str, list[str]] = {
    "D1": ["Q07", "Q08", "Q09", "Q10"],
    "D2": ["Q11", "Q12", "Q13", "Q14"],
    "D3": ["Q15", "Q16", "Q17", "Q18"],
    "D4": ["Q19", "Q20", "Q21", "Q22"],
    "D5": ["Q23", "Q24", "Q25", "Q26", "Q27"],
    "D6": ["Q28", "Q29", "Q30", "Q31", "Q32"],
    "D7": ["Q33", "Q34", "Q35", "Q36"],
}

DIMENSION_LABELS: dict[str, str] = {
    "D1": "Strategy and Leadership",
    "D2": "Tooling and Integration",
    "D3": "Data and Knowledge Readiness",
    "D4": "Skills and Culture",
    "D5": "GenAI Across the SDLC",
    "D6": "Governance and Responsible AI",
    "D7": "Measurement of Value",
}

DIMENSION_CSV_MAP: dict[str, str] = {
    "Strategy and leadership": "D1",
    "Tooling and integration": "D2",
    "Data and knowledge readiness": "D3",
    "Skills and culture": "D4",
    "GenAI across the software development lifecycle": "D5",
    "Governance and responsible AI": "D6",
    "Measurement of value": "D7",
}

DEMOGRAPHIC_ITEMS: list[str] = ["Q01", "Q02", "Q03", "Q04", "Q05", "Q06"]
MATURITY_ITEMS: list[str] = [q for qs in DIMENSIONS.values() for q in qs]
DELIVERY_EFFECTIVENESS_ITEMS: list[str] = ["Q37", "Q38", "Q39", "Q40", "Q41", "Q42"]
ORG_PERFORMANCE_ITEMS: list[str] = ["Q43", "Q44", "Q45", "Q46", "Q47", "Q48"]
ADOPTION_INFO_ITEMS: list[str] = ["Q49", "Q50", "Q51", "Q52", "Q53", "Q54"]

MATURITY_LEVELS: dict[int, str] = {
    1: "Level 1: Exploring",
    2: "Level 2: Experimenting",
    3: "Level 3: Standardizing",
    4: "Level 4: Scaling",
    5: "Level 5: Transformative",
}


def ensure_project_dirs() -> None:
    """Create output directories if they do not exist (leaving data/external/ untouched)."""
    for path in (
        DATA_DIR,
        PROCESSED_DIR,
        SCHEMAS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)

