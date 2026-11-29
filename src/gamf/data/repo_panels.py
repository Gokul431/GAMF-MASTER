"""Loaders and schema adapters for GH Archive, AIDev, DevGPT, and Public Jira datasets."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from gamf.config import DATASET_DIR, PROCESSED_DIR, RANDOM_SEED


def stream_gharchive_jsonl_gz(
    path: Path,
    max_events: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream GH Archive .json.gz events line-by-line without loading the archive into memory."""
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            yield json.loads(line)
            count += 1
            if max_events is not None and count >= max_events:
                break


def load_gharchive_events(
    directory: Path | None = None,
    max_events_per_file: int = 50_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load local GH Archive .json.gz files if present, or report unavailable status."""
    search_dir = directory or (DATASET_DIR / "gharchive")
    files = sorted(search_dir.glob("*.json.gz")) if search_dir.exists() else []
    if not files:
        return pd.DataFrame(), {
            "source": "gharchive",
            "status": "not_downloaded",
            "search_dir": str(search_dir),
            "note": "Use dataset/stackoverflow/gharchive.py template to fetch hourly archives when needed.",
        }

    records: list[dict[str, Any]] = []
    for fpath in files:
        for ev in stream_gharchive_jsonl_gz(fpath, max_events=max_events_per_file):
            repo = ev.get("repo", {}) or {}
            records.append(
                {
                    "event_id": ev.get("id"),
                    "event_type": ev.get("type"),
                    "repo_id": repo.get("id"),
                    "repo_name": repo.get("name"),
                    "created_at": ev.get("created_at"),
                }
            )
    df = pd.DataFrame(records)
    return df, {
        "source": "gharchive",
        "status": "loaded",
        "files_read": len(files),
        "rows": int(len(df)),
    }


def _load_tabular_chunked(
    search_dir: Path,
    patterns: tuple[str, ...],
    source_name: str,
    chunksize: int = 25_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generic chunked CSV/Parquet/JSONL loader for external secondary datasets."""
    if not search_dir.exists():
        return pd.DataFrame(), {"source": source_name, "status": "not_downloaded", "search_dir": str(search_dir)}

    matched: list[Path] = []
    for pat in patterns:
        matched.extend(sorted(search_dir.glob(pat)))
    if not matched:
        return pd.DataFrame(), {"source": source_name, "status": "not_downloaded", "search_dir": str(search_dir)}

    frames: list[pd.DataFrame] = []
    for path in matched:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
                frames.append(chunk)
        elif suffix == ".parquet":
            frames.append(pd.read_parquet(path))
        elif suffix in {".jsonl", ".json"}:
            frames.append(pd.read_json(path, lines=(suffix == ".jsonl")))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df, {"source": source_name, "status": "loaded", "files_read": len(matched), "rows": int(len(df))}


def load_aidev_panel(directory: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load AIDev dataset if present under dataset/aidev/."""
    return _load_tabular_chunked(directory or (DATASET_DIR / "aidev"), ("*.csv", "*.parquet", "*.jsonl"), "aidev")


def load_devgpt_panel(directory: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load DevGPT dataset if present under dataset/devgpt/."""
    return _load_tabular_chunked(directory or (DATASET_DIR / "devgpt"), ("*.csv", "*.parquet", "*.jsonl", "*.json"), "devgpt")


def load_jira_panel(directory: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Public Jira dataset if present under dataset/jira/."""
    return _load_tabular_chunked(directory or (DATASET_DIR / "jira"), ("*.csv", "*.parquet"), "jira")


def prepare_did_repository_panel(
    n_repos: int = 120,
    n_periods: int = 16,
    seed: int = RANDOM_SEED,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build longitudinal repository panel for staggered DiD (empirical if local dumps exist, else simulated).

    Columns:
        repo_id, firm_id, period, cohort_g (0 = never treated, else adoption period),
        treated (0/1), rel_time (period - cohort_g or NaN), cycle_time_hours,
        throughput_prs, defect_rate, data_provenance.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (PROCESSED_DIR / "did_repository_panel.parquet")

    gh_df, gh_meta = load_gharchive_events()
    aidev_df, _ = load_aidev_panel()
    jira_df, _ = load_jira_panel()

    if not gh_df.empty and {"repo_id", "period", "cohort_g", "cycle_time_hours", "throughput_prs", "defect_rate"}.issubset(gh_df.columns):
        gh_df["data_provenance"] = "empirical_gharchive"
        gh_df.to_parquet(target, index=False)
        return gh_df, {"provenance": "empirical", "rows": int(len(gh_df)), "source_meta": gh_meta}

    rng = np.random.default_rng(seed)
    # Staggered adoption cohorts: periods 6, 9, 12, and never-treated (0)
    cohorts = np.array([6, 9, 12, 0])
    cohort_probs = np.array([0.28, 0.27, 0.20, 0.25])
    repo_cohorts = rng.choice(cohorts, size=n_repos, p=cohort_probs)

    repo_base_cycle = rng.uniform(18.0, 48.0, size=n_repos)
    repo_base_tp = rng.uniform(12.0, 45.0, size=n_repos)
    repo_base_def = rng.uniform(0.04, 0.14, size=n_repos)
    # Time macro trend common to all repos (ensuring parallel pre-trends)
    period_trend_cycle = np.linspace(0.0, -1.8, n_periods)
    period_trend_tp = np.linspace(0.0, 2.5, n_periods)
    period_trend_def = np.linspace(0.0, -0.005, n_periods)

    rows: list[dict[str, Any]] = []
    for idx in range(n_repos):
        repo_id = f"REPO_{idx + 1:04d}"
        firm_id = f"FIRM_{(idx % 60) + 1:03d}"
        g = int(repo_cohorts[idx])
        # Cohort-specific heterogeneous ATT ramps slightly after adoption
        for t in range(1, n_periods + 1):
            treated = int(g > 0 and t >= g)
            rel_time = (t - g) if g > 0 else np.nan
            ramp = min(1.0, 0.6 + 0.15 * max(0, t - g)) if treated else 0.0

            cycle_effect = -6.2 * ramp if treated else 0.0
            tp_effect = 7.4 * ramp if treated else 0.0
            def_effect = -0.024 * ramp if treated else 0.0

            cycle = max(4.0, repo_base_cycle[idx] + period_trend_cycle[t - 1] + cycle_effect + rng.normal(0, 1.8))
            tp = max(1.0, repo_base_tp[idx] + period_trend_tp[t - 1] + tp_effect + rng.normal(0, 2.2))
            defect = float(np.clip(repo_base_def[idx] + period_trend_def[t - 1] + def_effect + rng.normal(0, 0.009), 0.005, 0.35))

            rows.append(
                {
                    "repo_id": repo_id,
                    "firm_id": firm_id,
                    "period": t,
                    "cohort_g": g,
                    "treated": treated,
                    "rel_time": rel_time,
                    "cycle_time_hours": round(float(cycle), 3),
                    "throughput_prs": round(float(tp), 3),
                    "defect_rate": round(defect, 5),
                    "data_provenance": "simulated_did_panel",
                }
            )

    panel = pd.DataFrame(rows)
    panel.to_parquet(target, index=False)
    return panel, {
        "provenance": "simulated_due_to_missing_raw_dumps",
        "empirical_sources_present": {
            "gharchive": not gh_df.empty,
            "aidev": not aidev_df.empty,
            "devgpt": False,
            "jira": not jira_df.empty,
        },
        "n_repos": n_repos,
        "n_periods": n_periods,
        "rows": int(len(panel)),
        "output_path": str(target),
    }

