# Chapter 4 package

Prepared 29 November 2026. Contains information from the Stack Overflow Developer Survey 2023-2025, made
available under the ODbL v1.0. All tables and figures are aggregates; no respondent-level data are included.

## Contents
| Folder | Contents |
|---|---|
| `plan/` | `analysis_plan.md` (frozen plan, Amendments 1-4) and `plan_commit_history.txt` (git commit times) |
| `results/` | `results_table.csv` (every hypothesis H1a-H5d with estimate, CI, rule and decision), `test_log.json` (every test run) and the detailed result tables |
| `tables/` | Formatted Tables 4.1-4.16 (Table 4.16 is post-hoc, not pre-registered) |
| `figures/` | Figures 4.1-4.11 as PNG (300 dpi) and PDF (vector); captions in `figures/README.md` |
| `provenance/` | `data_provenance.md` (Section 4.1 text), SHA-256 checks against official sources, sample-size audit |
| `results_report.md` | Results by objective, deviations and limitations |

Plan commit times (IST, UTC+05:30): 380e587 18:57:59 plan frozen; 8624e8a 19:16:37 Amendment 1; bcf3990 20:06:10
Amendment 2; e83d8bd 20:52:13 Amendment 3 (all 24 Nov 2026); e03fae6 Amendment 4 (29 Nov 2026, administrative
folder mapping). Timing relative to results: `provenance/data_provenance.md`, Section 4.1.2.
These commit IDs are in the researcher's local repository; the public repository
(https://github.com/Gokul431/GAMF-MASTER) is a single snapshot commit of 29 November 2026.

Sample sizes: RO1 9,387 (EFA 4,693 / CFA 4,694 / invariance 7,722); RO2 23,279; RO3 9,016; RO4 615 services and
14,968 product professionals (13,512 in the main comparison); RO5 25,690 / 28,087 / 46,859 (2025 / 2024 / 2023).

## Decisions confirmed by the researcher (24 November 2026)
- **Title:** "GAMF: A Generative AI Adoption Maturity Framework for Software Organizations - Expert Validation and
  Developer-Level Evidence from the Stack Overflow Surveys 2023-2025".
- **Expert panel: will run**, after ethics approval. Until the forms are returned and analysed
  (`src/21_expert_panel.py`), Chapter 4 presents the panel as a protocol (Amendment 3) with no results. If it does
  not run, the title changes to the developer-led alternative.

## Not included
- Expert-panel results: the panel has not run yet.
- GAMF questionnaire results: the questionnaire was not administered.
- SYNTHETIC software-test outputs (kept separately in `tests/outputs_SYNTHETIC/`; not results).
