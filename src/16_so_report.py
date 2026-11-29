"""Assemble the reframed (developer-level, Stack Overflow) results: test log, results table, thesis tables, report.

"Objective met" means every pre-specified hypothesis of the objective was tested and reported; it does not mean
the hypotheses were supported. Support is reported per hypothesis.
"""

from __future__ import annotations

import json
import subprocess

import pandas as pd

from gamf.analysis.common import OUTPUTS_DIR, RESULTS_DIR, ROOT, TABLES_DIR, ensure_dirs

LOGS = ["SO2025_RO1_scales_tests.json", "SO2025_RO2_profiles_tests.json", "SO2025_RO3_pls_tests.json", "SO2025_RO4_benchmark_tests.json",
        "SO2025_O5_trust_gap_tests.json", "SO2025_O5_so_harmonise_tests.json", "SO2025_RO5_extensions_tests.json"]
OBJ = {
    "RO1": "Validate developer-level AI Impact and AI Barrier scales",
    "RO2": "Identify developer GenAI-adoption profiles",
    "RO3": "Adoption -> perceived impact -> job satisfaction (PLS-SEM), InfoSec moderation",
    "RO4": "Compare IT-services and product developers (entropy-balanced)",
    "RO5": "Drivers of the AI trust-use gap and their stability 2023-2025",
}
HYP = {
    "H1a": "Two-factor structure (EFA)", "H1b": "CFA fit", "H1c": "Reliability (alpha, CR)", "H1d": "Convergent validity (AVE)",
    "H1e": "Discriminant validity (HTMT)", "H1f": "Scalar invariance across org size", "H2": "Five adoption profiles",
    "H3a": "ADOPT -> IMPACT > 0", "H3b": "IMPACT -> JOBSAT > 0", "H3c": "Indirect ADOPT -> IMPACT -> JOBSAT > 0",
    "H3d": "InfoSec restrictions weaken ADOPT -> IMPACT", "H4a": "Services report higher AI use", "H4b": "Services differ in AI trust",
    "H4c": "Services report higher productivity impact", "H5a": "Context predicts the trust-use gap", "H5b": "LightGBM beats linear baseline",
    "H5c": "Same drivers for services and product developers", "H5d": "Drivers stable 2023-2025",
}
DECISIONS = ("supported", "not supported", "partially supported", "not tested (blocked)", "not tested (data unavailable)")
TABLES = [
    ("SO2025", "RO1_efa_loadings", "Table 4.1 EFA loadings of the AI Impact and AI Barrier items", "Minres, oblimin, two factors; EFA half. Rule: loading >= .40, cross-loading < .30."),
    ("SO2025", "RO1_cfa_fit", "Table 4.2 CFA fit of the two-factor model", "ML on the CFA half. Acceptable: CFI/TLI >= .90, RMSEA <= .08, SRMR <= .08."),
    ("SO2025", "RO1_reliability", "Table 4.3 Reliability and convergent validity", "alpha >= .70, CR > .70, AVE > .50."),
    ("SO2025", "RO1_invariance", "Table 4.4 Measurement invariance across organization size", "A step holds if dCFI >= -.010 and dRMSEA <= .015."),
    ("SO2025", "RO2_model_sweep", "Table 4.5 Profile model comparison (K = 2-6)", "BIC, entropy, bootstrap stability (50 resamples) and smallest class."),
    ("SO2025", "RO2_criteria_preferences", "Table 4.6 K preferred by each criterion", "Agreement of criteria with the frozen selection rule."),
    ("SO2025", "RO2_profile_means", "Table 4.7 Developer adoption profiles", "Indicator means (0-4 scales; SDLC 0-1), gap, job satisfaction and productivity impact per profile."),
    ("SO2025", "RO3_paths", "Table 4.8 PLS-SEM structural paths", "Standardized paths, 5,000 bootstrap percentile CI, f2."),
    ("SO2025", "RO3_r2_q2_srmr", "Table 4.9 Explanatory and predictive power", "R2, construct-level Q2_predict (10-fold x 10), saturated SRMR."),
    ("SO2025", "RO4_benchmark", "Table 4.10 IT-services vs product developers", "Hedges g after entropy balancing on role, experience and org size; 2,000 bootstrap CI. Descriptive, not causal."),
    ("SO2025", "O5_model_performance", "Table 4.11 Predicting the trust-use gap", "Out-of-fold, GroupKFold by country, country-cluster bootstrap CI."),
    ("SO2025", "O5_shap_importance_primary", "Table 4.12 Drivers of the trust-use gap (SO 2025)", "Mean |SHAP| per predictor."),
    ("SO2025", "RO5_H5c_driver_agreement", "Table 4.13 Driver agreement: services vs product developers", "SHAP importances per group (Industry excluded)."),
    ("SO2023-25", "RO5_H5d_gap_trend", "Table 4.14 Trust-use gap 2023-2025", "Harmonised gap (any use = 1, plan = 0.5, never = 0, minus trust 0-1), 95% CI."),
    ("SO2023-25", "RO5_H5d_stability", "Table 4.15 Stability of gap drivers across years", "Top-5 overlap and Spearman rho of SHAP importances vs 2025."),
    ("SO2023-25", "RO5_posthoc_users_only_trust", "Table 4.16 AI use and trust among users, 2023-2025 (POST-HOC)",
     "Not pre-registered. Added because the 2024 survey asked the trust question only of AI users, which makes the pre-registered 2024 gap non-comparable."),
]


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def md(df: pd.DataFrame) -> str:
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(fmt(r[c]) for c in df.columns) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


def main() -> None:
    ensure_dirs()
    tests = []
    for f in LOGS:
        p = RESULTS_DIR / f
        if p.exists():
            payload = json.loads(p.read_text(encoding="utf-8"))
            for t in payload["tests"]:
                t["objective"] = "RO5" if t["objective"] == "O5" else t["objective"]
                tests.append(t | {"script": payload["script"]})
    commit = subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=iso", "--", "analysis_plan.md"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (RESULTS_DIR / "test_log.json").write_text(json.dumps({"plan_commit": commit, "n_tests": len(tests), "tests": tests}, indent=2), encoding="utf-8")

    rows = []
    for h, desc in HYP.items():
        recs = [t for t in tests if t["hypothesis"] == h and t["status"] in DECISIONS]
        r = recs[-1] if recs else {}
        rows.append({"objective": f"RO{h[1]}", "hypothesis": h, "description": desc, "estimate": r.get("estimate"), "ci_low": r.get("ci_low"),
                     "ci_high": r.get("ci_high"), "p_value": r.get("p_value"), "criterion": r.get("criterion", ""), "status": r.get("status", "not run"),
                     "data": r.get("data_label", ""), "notes": r.get("notes", "")})
    hyp = pd.DataFrame(rows)
    obj = []
    for o, desc in OBJ.items():
        h = hyp[hyp["objective"] == o]
        tested = h[h["status"].isin(DECISIONS[:3])]
        sup = int((h["status"] == "supported").sum())
        status = "met" if len(tested) == len(h) else ("partly met" if len(tested) else "not met")
        obj.append({"objective": o, "hypothesis": "(objective)", "description": desc, "status": status,
                    "notes": f"{len(tested)}/{len(h)} hypotheses tested; {sup} supported, "
                             f"{int((h['status'] == 'partially supported').sum())} partially, {int((h['status'] == 'not supported').sum())} not supported"})
    obj = pd.DataFrame(obj)
    pd.concat([obj, hyp], ignore_index=True).to_csv(RESULTS_DIR / "results_table.csv", index=False)

    written = []
    for label, stem, title, desc in TABLES:
        p = RESULTS_DIR / f"{label}_{stem}.csv"
        if p.exists():
            (TABLES_DIR / f"{label}_{stem}.md").write_text(f"# {title}\n\nSource: Stack Overflow Developer Survey ({label}), professional developers. {desc}\n\n{md(pd.read_csv(p))}\n", encoding="utf-8")
            written.append((title, f"{label}_{stem}.md"))

    L = ["# Results Report - GenAI Adoption among Software Developers (Stack Overflow 2023-2025)", "",
         f"Analysis plan frozen at `380e587`; reframing pre-registered in Amendment 2 (latest plan commit `{commit}`). Seed 42. "
         f"{len(tests)} tests logged in `outputs/results/test_log.json`, including non-significant and failed tests. All data are real public "
         "Stack Overflow survey responses (professional developers). Earlier SYNTHETIC pipeline-test outputs are separate and are not results.", "",
         "\"Met\" means every pre-specified hypothesis was tested and reported; it does not mean the hypotheses were supported.", "",
         "## Objective status", "", md(obj[["objective", "description", "status", "notes"]]), ""]
    for o, desc in OBJ.items():
        L += [f"## {o} {desc}", "", md(hyp[hyp["objective"] == o].drop(columns=["objective"])), ""]
    L += ["## Thesis tables (Chapter 4)", ""] + [f"- {t}: `outputs/tables/{f}`" for t, f in written] + [""]
    L += ["## Deviations", "",
          "- PLS-SEM estimated with the Python implementation (R/seminr unavailable, Amendment 1); Q2_predict at construct level.",
          "- H5c: `Industry` excluded from the group models because it is constant within each group by construction (it defines the groups).",
          "- RO4 bootstrap resamples the balanced product group with fixed entropy-balancing weights (weights not re-estimated per resample).",
          "- RO1 invariance and CFA use ML on Pearson covariances of 5-point items (ordinal estimators unavailable in the Python stack).", "",
          "## Limitations", "",
          "- **Data source.** Stack Overflow respondents are self-selected and over-represent engaged users of the site; results do not generalize to all developers or to organizations.",
          "- **Level of analysis.** All findings are about individual developers. They do not test the organizational GAMF framework, whose seven dimensions and five levels remain a conceptual contribution for future validation (original O1-O4, untested).",
          "- **Measures.** Constructs were built from existing survey items, not designed for this study. The impact items were asked only of AI-agent users (about 10,000 respondents), the barrier items mix distinct concerns, job satisfaction is a single item, and all measures are self-reported.",
          "- **Causality.** The data are cross-sectional and observational. PLS-SEM paths, RO4 group differences and SHAP drivers are associations, not causal effects. Entropy balancing removes only the listed covariate differences.",
          "- **Year comparability.** The 2023/2024 surveys ask about AI use without frequency, so the cross-year gap uses a coarser use measure, and predictor categories differ slightly between years. "
          "In 2024 the trust question was answered only by AI users (mean harmonised use = 1.00), so the pre-registered 2024 gap (0.49) is not comparable with 2023/2025; "
          "a post-hoc users-only comparison (Table 4.16) is reported and labelled as such. H5d driver comparisons for 2024 are affected in the same way.",
          "- **Services definition.** 'IT services' is proxied by Industry = 'Computer Systems Design and Services' (n = 615 professionals); misclassification is possible.",
          "- **Disclosure.** Before Amendment 2, the analyst had seen the original O5 results and marginal frequencies of the reframed variables (listed in the amendment), but no relationships among the RO1-RO4 variables.",
          "- **What this analysis cannot establish.** Organizational maturity, project delivery effectiveness, organizational performance, or any causal effect of GenAI adoption.", ""]
    (OUTPUTS_DIR / "results_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(obj.to_string(index=False)); print(hyp[["hypothesis", "status", "estimate", "ci_low", "ci_high"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
