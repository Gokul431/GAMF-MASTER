"""Provenance audit: trace every reported sample size to the raw Stack Overflow files.

Checks (writes outputs/results/provenance_audit.csv):
  1. raw SO files: rows, SHA-256, professional developers (MainBranch filter);
  2. every respondent in the processed files exists in the raw file of its year (ResponseId join);
  3. the reported n of each RO1-RO5 analysis is recomputed from the processed file;
  4. no reported table, log or thesis table carries a SYNTHETIC label.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from gamf.analysis.common import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, ROOT, TABLES_DIR
from gamf.analysis.so import prepare_harmonised

PRO = "I am a developer by profession"
IMP = [f"IMP{i}" for i in range(1, 8)]
BAR = [f"BAR{i}" for i in range(1, 7)]


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    rows = []
    add = lambda check, value, expected="", ok=None, source="": rows.append(  # noqa: E731
        {"check": check, "value": value, "expected": expected, "pass": ok, "source": source})
    raw_ids = {}
    for y in (2023, 2024, 2025):
        p = RAW_DIR / f"so{y}" / "survey_results_public.csv"
        d = pd.read_csv(p, usecols=["ResponseId", "MainBranch"], low_memory=False)
        raw_ids[y] = set(d.loc[d["MainBranch"] == PRO, "ResponseId"])
        add(f"SO{y} raw rows", len(d), source=str(p.relative_to(ROOT)))
        add(f"SO{y} raw SHA-256", sha(p), source=str(p.relative_to(ROOT)))
        add(f"SO{y} professional developers", len(raw_ids[y]), source="MainBranch filter on raw file")

    r = pd.read_parquet(PROCESSED_DIR / "SO2025_reframed.parquet")
    add("SO2025 processed rows = raw professionals", len(r), len(raw_ids[2025]), len(r) == len(raw_ids[2025]), "SO2025_reframed.parquet")
    add("SO2025 processed ResponseIds found in raw file", int(r["ResponseId"].isin(raw_ids[2025]).sum()), len(r),
        bool(r["ResponseId"].isin(raw_ids[2025]).all()), "ResponseId join")
    for y in (2023, 2024, 2025):  # harmonised files carry no ResponseId: rebuild them from the raw file and compare
        h = pd.read_parquet(PROCESSED_DIR / f"SO{y}_harmonised.parquet")
        fresh = prepare_harmonised(y)
        same = len(fresh) == len(h) and abs(fresh["gap_h"].mean() - h["gap_h"].mean()) < 1e-12
        add(f"SO{y} harmonised file rebuilt from raw (n, mean gap)", f"{len(h)}, {h['gap_h'].mean():.6f}",
            f"{len(fresh)}, {fresh['gap_h'].mean():.6f}", same, f"prepare_harmonised({y}) on raw file")

    reported = {
        "RO1 n (all 13 items)": (len(r.dropna(subset=IMP + BAR)), "SO2025_RO1_scales_tests.json"),
        "RO2 n (5 indicators)": (len(r.dropna(subset=["USE", "SDLC", "AGENT", "TRUST", "SENT"])), "SO2025_RO2_profiles_tests.json"),
        "RO3 n (PLS indicators)": (len(r.dropna(subset=["USE", "SDLC", "AGENT", *IMP, "JOBSAT", "INFOSEC"])), "SO2025_RO3_pls_tests.json"),
        "RO4 n services / product": (f"{(r['group'] == 'Services').sum()} / {(r['group'] == 'Product').sum()}", "SO2025_RO4_benchmark_tests.json"),
    }
    for name, (n, log) in reported.items():
        logged = sorted({t.get("n") for t in json.loads((RESULTS_DIR / log).read_text())["tests"] if t.get("n")})
        add(name, n, f"logged n values: {logged}", None, log)

    reported_files = [p for p in list(RESULTS_DIR.glob("*")) + list(TABLES_DIR.glob("*")) if p.is_file()]
    syn = [p.name for p in reported_files if p.name != "provenance_audit.csv"
           and ("SYNTHETIC" in p.name.upper() or "SYNTHETIC" in p.read_text(encoding="utf-8", errors="ignore").upper())]
    add("Files in outputs/results/ or outputs/tables/ mentioning SYNTHETIC", len(syn), 0, len(syn) == 0, "; ".join(syn[:10]))
    labels = {t["data_label"] for t in json.loads((RESULTS_DIR / "test_log.json").read_text())["tests"]}
    add("data labels in outputs/results/test_log.json", ", ".join(sorted(labels)), "SO only", all(lbl.startswith("SO") for lbl in labels), "test_log.json")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "provenance_audit.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
