"""Step 8 - Assemble the test log, results table, thesis tables and results report.

Every test written by steps 1-7 is merged into one JSON log. Survey-based results are labelled with the data
mode; in SYNTHETIC mode every survey-based file name and table carries SYNTHETIC and the report states that
these are pipeline tests, not findings.
"""

from __future__ import annotations

import json
import subprocess

import pandas as pd

from gamf.analysis.common import OUTPUTS_DIR, RESULTS_DIR, SO_LABEL, SURVEY_LABEL, TABLES_DIR, TEST_DIR, ensure_dirs, results_dir

SYN = SURVEY_LABEL == "SYNTHETIC"
SUFFIX = "_SYNTHETIC_PIPELINE_TEST" if SYN else ""
OUT_RES = results_dir(SURVEY_LABEL)
OUT_THESIS = TEST_DIR / "tables" if SYN else TABLES_DIR
OUT_REPORT = TEST_DIR if SYN else OUTPUTS_DIR
OBJECTIVES = {
    "O1": "Instrument validation (EFA/CFA, reliability, validity, invariance)",
    "O2": "Maturity profiles (GMM/LPA, K = 2-6)",
    "O3": "Maturity -> delivery effectiveness -> performance (PLS-SEM)",
    "O4": "Benchmark against SO 2025 developers",
    "O5": "Trust-use gap drivers (SO 2025, LightGBM + SHAP)",
}
HYPOTHESES = {
    "H1a": "7-factor structure of the 30 maturity items (EFA)", "H1b": "7-factor CFA fits",
    "H1c": "Internal consistency (alpha, CR) of D1-D7", "H1d": "Convergent validity (AVE) of D1-D7",
    "H1e": "Discriminant validity (HTMT < .85)", "H1f": "Measurement invariance across firm-size bands",
    "H2": "Five maturity profiles", "H3a": "Maturity -> DELIV > 0", "H3b": "DELIV -> PERF > 0",
    "H3c": "Indirect Maturity -> DELIV -> PERF > 0", "H3d": "D6 strengthens Maturity -> DELIV",
    "H4a": "Higher AI use than weighted SO 2025", "H4b": "Different AI trust", "H4c": "Higher perceived productivity",
    "H5a": "Developer context predicts the trust-use gap", "H5b": "LightGBM beats linear baseline",
    "H5c": "Same drivers in service-firm sample", "H5d": "Drivers stable 2023-2025",
}


def load_logs() -> tuple[list[dict], list[dict]]:
    tests, scripts = [], []
    for f in sorted(set(OUT_RES.glob("*_tests.json")) | set(RESULTS_DIR.glob("*_tests.json"))):
        if not (f.name.startswith(SURVEY_LABEL + "_") or f.name.startswith(SO_LABEL + "_")):
            continue
        payload = json.loads(f.read_text(encoding="utf-8"))
        scripts.append({"file": f.name, "script": payload["script"], "data_label": payload["data_label"]})
        for t in payload["tests"]:
            tests.append(t | {"script": payload["script"]})
    return tests, scripts


def hypothesis_rows(tests: list[dict]) -> pd.DataFrame:
    """One summary row per hypothesis: the overall decision record (last record whose status is a decision)."""
    decisions = ("supported", "not supported", "partially supported", "not tested (blocked)", "not tested (data unavailable)")
    rows = []
    for h, desc in HYPOTHESES.items():
        recs = [t for t in tests if t["hypothesis"] == h and t["status"] in decisions]
        if not recs:
            rows.append({"objective": f"O{h[1]}", "hypothesis": h, "description": desc, "status": "not run", "data_label": ""})
            continue
        r = recs[-1]
        rows.append({
            "objective": r["objective"], "hypothesis": h, "description": desc, "test": r["test"],
            "estimate": r["estimate"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
            "criterion": r["criterion"], "status": r["status"], "n": r["n"], "data_label": r["data_label"], "notes": r["notes"],
        })
    return pd.DataFrame(rows)


def objective_status(hyp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for o, desc in OBJECTIVES.items():
        h = hyp[hyp["objective"] == o]
        labels = set(h["data_label"]) - {""}
        tested = h[~h["status"].str.startswith("not tested") & (h["status"] != "not run")]
        if tested.empty:
            status, why = "not met", "no hypothesis could be tested (blocked / data unavailable)"
        elif SYN and labels == {"SYNTHETIC"}:
            status, why = "not met", "pipeline verified on SYNTHETIC data only; requires real questionnaire responses"
        elif len(tested) < len(h):
            status, why = "partly met", f"{len(tested)}/{len(h)} hypotheses testable with available data"
        else:
            status, why = "met", "all pre-specified hypotheses tested and reported"
        rows.append({"objective": o, "hypothesis": "(objective)", "description": desc, "status": status, "notes": why,
                     "data_label": ", ".join(sorted(labels))})
    return pd.DataFrame(rows)


def fmt(v, nd=3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def md_table(df: pd.DataFrame, nd: int = 3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def read(stem: str, label: str) -> pd.DataFrame | None:
    p = results_dir(label) / f"{label}_{stem}.csv"
    return pd.read_csv(p) if p.exists() else None


def write_tables() -> list[tuple[str, str]]:
    ensure_dirs()
    tag = " [SYNTHETIC PIPELINE TEST - NOT A FINDING]" if SYN else ""
    specs = [
        (SURVEY_LABEL, "sample_flow", "Table 4.1 Sample flow", "Responses received, exclusions under the frozen rules, and analysed sample."),
        (SURVEY_LABEL, "O1_reliability_validity", "Table 4.2 Reliability and convergent validity", "Cronbach's alpha, composite reliability (CR) and AVE from the CFA half; thresholds alpha >= .70, CR > .70, AVE > .50."),
        (SURVEY_LABEL, "O1_cfa_fit", "Table 4.3 CFA model fit", "Seven correlated factors, ML; acceptable fit CFI/TLI >= .90, RMSEA <= .08, SRMR <= .08."),
        (SURVEY_LABEL, "O1_htmt", "Table 4.4 Heterotrait-monotrait ratios", "HTMT for every construct pair; values >= .85 indicate a discriminant-validity problem."),
        (SURVEY_LABEL, "O1_invariance", "Table 4.5 Measurement invariance across firm-size bands", "Configural, metric and scalar models; a step holds if dCFI >= -.010 and dRMSEA <= .015."),
        (SURVEY_LABEL, "O2_model_sweep", "Table 4.6 Profile model comparison", "GMM and LPA solutions for K = 2-6 with BIC, entropy, bootstrap stability and smallest class."),
        (SURVEY_LABEL, "O2_criteria_preferences", "Table 4.7 K preferred by each criterion", "Shows where the selection criteria agree or disagree with the frozen selection rule."),
        (SURVEY_LABEL, "O2_profile_means", "Table 4.8 Profile means", "Mean dimension and outcome scores per selected profile (Profile 1 = least mature)."),
        (SURVEY_LABEL, "O3_paths", "Table 4.9 PLS-SEM path estimates", "Standardized paths, 5,000-resample percentile 95% CI, bootstrap p and f2."),
        (SURVEY_LABEL, "O3_r2_q2_srmr", "Table 4.10 Explanatory and predictive power", "R2, construct-level Q2_predict (10-fold x 10) and saturated SRMR."),
        (SURVEY_LABEL, "O3_sensitivity", "Table 4.11 O3 sensitivity analyses", "Maturity including D6; respondent-level estimation with firm-cluster bootstrap."),
        (SURVEY_LABEL, "O4_status", "Table 4.12 O4 benchmark status", "Status of the SO 2025 benchmark comparison."),
        (SO_LABEL, "O5_sample_flow", "Table 4.13 SO 2025 sample", "Respondents, professional developers and the O5 analysis sample."),
        (SO_LABEL, "O5_model_performance", "Table 4.14 Trust-use gap prediction", "Out-of-fold performance (GroupKFold by country) with country-cluster bootstrap 95% CI."),
        (SO_LABEL, "O5_shap_importance_primary", "Table 4.15 Drivers of the trust-use gap", "Mean |SHAP| per predictor (primary feature set)."),
    ]
    written = []
    for label, stem, title, desc in specs:
        df = read(stem, label)
        if df is None:
            continue
        t = title + (tag if label == SURVEY_LABEL else " [SO 2025 - real public data]")
        OUT_THESIS.mkdir(parents=True, exist_ok=True)
        path = OUT_THESIS / f"{label}_{stem}.md"
        path.write_text(f"# {t}\n\n{desc}\n\n{md_table(df)}\n", encoding="utf-8")
        written.append((title, path.name))
    return written


def main() -> None:
    ensure_dirs()
    tests, scripts = load_logs()
    commit = subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=iso", "--", "analysis_plan.md"],
                            capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (OUT_RES / f"test_log{SUFFIX}.json").write_text(json.dumps(
        {"survey_data_label": SURVEY_LABEL, "plan_commit": commit, "n_tests": len(tests), "scripts": scripts, "tests": tests},
        indent=2), encoding="utf-8")
    hyp = hypothesis_rows(tests)
    obj = objective_status(hyp)
    table = pd.concat([obj, hyp], ignore_index=True)
    table.to_csv(OUT_RES / f"results_table{SUFFIX}.csv", index=False)
    written = write_tables()

    lines = [f"# GAMF Results Report{' - SYNTHETIC PIPELINE TEST' if SYN else ''}", ""]
    if SYN:
        lines += ["> **SYNTHETIC.** Every result for O1-O3 below was computed on generator output (seed 42), not on survey",
                  "> responses. These numbers verify that the pipeline runs and applies the frozen decision rules. They are not",
                  "> findings and must not be reported as evidence about software service organizations. O5 (SO 2025) is real",
                  "> public data.", ""]
    lines += [f"Analysis plan frozen at commit `{commit}`. Seed 42. {len(tests)} tests logged in "
              f"`outputs/results/test_log{SUFFIX}.json` (including non-significant, failed and blocked tests).", ""]
    lines += ["## Objective status", "", md_table(obj[["objective", "description", "status", "data_label", "notes"]]), ""]
    for o, desc in OBJECTIVES.items():
        lines += [f"## {o} {desc}", ""]
        h = hyp[hyp["objective"] == o][["hypothesis", "description", "test", "estimate", "ci_low", "ci_high", "p_value", "criterion", "status", "data_label", "notes"]]
        lines += [md_table(h), ""]
    lines += ["## Thesis tables", ""] + [f"- {t}: `outputs/tables/{p}`" for t, p in written] + [""]
    lines += ["## Limitations", ""]
    lines += [
        "- **Data source.** " + ("No real GAMF questionnaire responses were available. O1-O3 ran on synthetic data whose relationships were "
                                 "programmed into the generator, so their estimates are circular by construction (e.g. near-perfect CFA fit). "
                                 "Real responses are required before any O1-O4 claim can be made." if SYN else
                                 "GAMF responses come from a non-probability sample of service firms; results generalize only to similar firms."),
        "- **Sample.** Firm-level analyses (O2, O3) rely on the number of participating firms; analyses below the frozen minimums are labelled exploratory.",
        "- **Deviations.** (1) R/seminr was unavailable, so O3 estimates come from a Python re-implementation of the frozen specification "
        "(04b_pls_sem_python.py); 04_pls_sem.R is provided and must be run for the primary O3 result. (2) Q2_predict is computed at construct "
        "level (direct antecedents), not seminr's indicator-level PLSpredict. (3) factor_analyzer required a compatibility shim for scikit-learn "
        ">= 1.6 (no change to the method). All deviations are recorded in the Amendments section of analysis_plan.md.",
        "- **Items treated as continuous.** CFA and invariance use ML on Pearson covariances; ordinal estimators (WLSMV) were not available in the Python stack.",
        "- **Common-method and single-source bias.** Maturity and outcomes are self-reported by the same respondents; associations in O3 are not causal.",
        "- **O4 not tested.** The questionnaire has no individual AI-trust item and its AI-use items are organization-level, so the planned SO 2025 "
        "benchmark (H4a-H4c) and the cross-sample driver check (H5c) cannot be run without an amendment designating comparable items.",
        "- **O5 scope.** Drivers are predictive associations in SO 2025 developers, not causes; country-grouped validation guards against country leakage "
        "but not against other unobserved confounding. The untuned linear baseline outperformed LightGBM (H5b not supported). Stability across "
        "2023-2025 (H5d) was not tested because those files were not available.",
        "- **What the analysis cannot establish.** Causal effects of GenAI maturity on delivery or performance; representativeness of the global "
        "developer population (SO respondents are self-selected); and, in this run, anything about real service firms.",
    ]
    report = OUT_REPORT / f"results_report{SUFFIX}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(obj[["objective", "status", "notes"]].to_string(index=False))
    print(hyp[["hypothesis", "status", "data_label"]].to_string(index=False))
    print("Report:", report.name, "| tests:", len(tests))


if __name__ == "__main__":
    main()
