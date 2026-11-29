"""Shared settings for the pre-specified analysis pipeline (see analysis_plan.md).

Data mode
---------
GAMF_DATA_MODE=SYNTHETIC (default) runs the pipeline on generator output; every survey-based output is then
prefixed ``SYNTHETIC_`` and carries ``data_label = SYNTHETIC`` in every table.
GAMF_DATA_MODE=REAL with GAMF_SURVEY_PATH=<export file> runs it on real questionnaire responses.
Stack Overflow outputs are real public data and are labelled ``SO2025``.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
RESULTS_DIR = OUTPUTS_DIR / "results"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
# SYNTHETIC pipeline-test outputs never go to outputs/
TEST_DIR = ROOT / "tests" / "outputs_SYNTHETIC"
CONFIG_DIR = ROOT / "config"
CODEBOOK_PATH = ROOT / "instruments" / "gamf_questionnaire" / "GAMF_Company_Survey_Questionnaire.csv"
SO_SOURCE_DIR = ROOT / "data" / "external" / "stackoverflow_2025"

DATA_MODE = os.environ.get("GAMF_DATA_MODE", "SYNTHETIC").upper()
if DATA_MODE not in {"SYNTHETIC", "REAL"}:
    raise ValueError("GAMF_DATA_MODE must be SYNTHETIC or REAL")
SURVEY_LABEL = DATA_MODE  # used as file prefix and table label for survey-based outputs
SO_LABEL = "SO2025"
SURVEY_PATH = os.environ.get("GAMF_SURVEY_PATH")
ID_COL = os.environ.get("GAMF_ID_COL", "response_id")
FIRM_COL = os.environ.get("GAMF_FIRM_COL", "firm_id")

NA_TOKEN = "Not sure / Not applicable"

CONSTRUCTS: dict[str, list[str]] = {
    "D1": ["Q07", "Q08", "Q09", "Q10"],
    "D2": ["Q11", "Q12", "Q13", "Q14"],
    "D3": ["Q15", "Q16", "Q17", "Q18"],
    "D4": ["Q19", "Q20", "Q21", "Q22"],
    "D5": ["Q23", "Q24", "Q25", "Q26", "Q27"],
    "D6": ["Q28", "Q29", "Q30", "Q31", "Q32"],
    "D7": ["Q33", "Q34", "Q35", "Q36"],
    "DELIV": ["Q37", "Q38", "Q39", "Q40", "Q41", "Q42"],
    "PERF": ["Q43", "Q44", "Q45", "Q46", "Q47", "Q48"],
}
DIMENSIONS = [f"D{i}" for i in range(1, 8)]
MATURITY_ITEMS = [q for d in DIMENSIONS for q in CONSTRUCTS[d]]
LIKERT_ITEMS = [q for qs in CONSTRUCTS.values() for q in qs]
CONSTRUCT_LABELS = {
    "D1": "Strategy and Leadership",
    "D2": "Tooling and Integration",
    "D3": "Data and Knowledge Readiness",
    "D4": "Skills and Culture",
    "D5": "GenAI Across the SDLC",
    "D6": "Governance and Responsible AI",
    "D7": "Measurement of Value",
    "DELIV": "Delivery Effectiveness",
    "PERF": "Organizational Performance",
}


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def make_read_only(path: Path) -> None:
    path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def codebook_options(question_id: str) -> list[str]:
    cb = pd.read_csv(CODEBOOK_PATH, encoding="utf-8-sig")
    opts = cb.loc[cb["Question_ID"] == question_id, "Response_Options"].iloc[0]
    return [o.strip() for o in str(opts).split(";")]


def results_dir(label: str) -> Path:
    d = TEST_DIR / "results" if label == "SYNTHETIC" else RESULTS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_name(stem: str, label: str = SURVEY_LABEL, ext: str = "csv") -> Path:
    return results_dir(label) / f"{label}_{stem}.{ext}"


def save_table(df: pd.DataFrame, stem: str, label: str = SURVEY_LABEL) -> Path:
    """Save a results table; every table carries its data label as the first column."""
    ensure_dirs()
    out = df.copy()
    out.insert(0, "data_label", label)
    path = out_name(stem, label)
    out.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Test log: every test that is run is recorded, whatever its outcome.
# ---------------------------------------------------------------------------
@dataclass
class TestRecord:
    objective: str
    hypothesis: str
    test: str
    data_label: str
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    criterion: str = ""
    status: str = ""  # supported / not supported / partially supported / not tested / descriptive
    n: int | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class TestLog:
    def __init__(self, script: str, label: str):
        self.script = script
        self.label = label
        self.records: list[TestRecord] = []

    def add(self, **kwargs: Any) -> TestRecord:
        kwargs.setdefault("data_label", self.label)
        for k in ("estimate", "ci_low", "ci_high", "p_value"):
            v = kwargs.get(k)
            if v is not None:
                v = float(v)
                kwargs[k] = None if not np.isfinite(v) else v
        rec = TestRecord(**kwargs)
        self.records.append(rec)
        return rec

    def save(self) -> Path:
        ensure_dirs()
        path = results_dir(self.label) / f"{self.label}_{self.script}_tests.json"
        payload = {"script": self.script, "data_label": self.label, "seed": SEED, "tests": [asdict(r) for r in self.records]}
        path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
        return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def holm(p_values: list[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values (None entries are passed through)."""
    idx = [i for i, p in enumerate(p_values) if p is not None]
    ps = np.array([p_values[i] for i in idx], dtype=float)
    out: list[float | None] = list(p_values)
    if len(ps) == 0:
        return out
    order = np.argsort(ps)
    m = len(ps)
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[j]))
        out[idx[j]] = running
    return out
