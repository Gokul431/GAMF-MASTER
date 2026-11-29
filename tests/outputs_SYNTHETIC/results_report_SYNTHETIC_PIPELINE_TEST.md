# GAMF Results Report - SYNTHETIC PIPELINE TEST

> **SYNTHETIC.** Every result for O1-O3 below was computed on generator output (seed 42), not on survey
> responses. These numbers verify that the pipeline runs and applies the frozen decision rules. They are not
> findings and must not be reported as evidence about software service organizations. O5 (SO 2025) is real
> public data.

Analysis plan frozen at commit `380e587 2026-11-24 18:57:59 +0530`. Seed 42. 84 tests logged in `results/test_log_SYNTHETIC_PIPELINE_TEST.json` (including non-significant, failed and blocked tests).

## Objective status

| objective | description | status | data_label | notes |
|---|---|---|---|---|
| O1 | Instrument validation (EFA/CFA, reliability, validity, invariance) | not met | SYNTHETIC | pipeline verified on SYNTHETIC data only; requires real questionnaire responses |
| O2 | Maturity profiles (GMM/LPA, K = 2-6) | not met | SYNTHETIC | pipeline verified on SYNTHETIC data only; requires real questionnaire responses |
| O3 | Maturity -> delivery effectiveness -> performance (PLS-SEM) | not met | SYNTHETIC | pipeline verified on SYNTHETIC data only; requires real questionnaire responses |
| O4 | Benchmark against SO 2025 developers | not met | SYNTHETIC | no hypothesis could be tested (blocked / data unavailable) |
| O5 | Trust-use gap drivers (SO 2025, LightGBM + SHAP) | partly met | SO2025 | 2/4 hypotheses testable with available data |

## O1 Instrument validation (EFA/CFA, reliability, validity, invariance)

| hypothesis | description | test | estimate | ci_low | ci_high | p_value | criterion | status | data_label | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| H1a | 7-factor structure of the 30 maturity items (EFA) | 7-factor structure (parallel analysis + loading rule) | 25.000 |  |  |  | 7 factors retained AND all 30 items load >= .40 on intended factor, no cross-loading >= .30 | partially supported | SYNTHETIC | 25/30 items meet the loading rule; parallel analysis retained 1 |
| H1b | 7-factor CFA fits | CFA 7-factor fit (all four indices) | 0.995 |  |  |  | CFI>=.90, TLI>=.90, RMSEA<=.08, SRMR<=.08 | supported | SYNTHETIC | chi2=435.05, df=384; good-fit thresholds met: True; converged=True |
| H1c | Internal consistency (alpha, CR) of D1-D7 | H1c across D1-D7 | 7.000 |  |  |  | all 7 constructs pass | supported | SYNTHETIC | 7/7 constructs pass |
| H1d | Convergent validity (AVE) of D1-D7 | H1d across D1-D7 | 7.000 |  |  |  | all 7 constructs pass | supported | SYNTHETIC | 7/7 constructs pass |
| H1e | Discriminant validity (HTMT < .85) | HTMT all D1-D7 pairs < .85 | 0.900 |  |  |  | every HTMT < .85 | not supported | SYNTHETIC | pairs >= .85: D1-D2=0.900; D1-D4=0.865; D1-D5=0.887; D1-D6=0.869; D1-D7=0.886; D2-D4=0.852; D2-D5=0.892; D2-D6=0.852; D2-D7=0.856; D3-D4=0.890; D3-D6=0.881; D3-D7=0.868; D4-D5=0.881; D4-D6=0.884; D4-D7=0.884; D5-D6=0.884; D5-D7=0.877; D6-D7=0.887 |
| H1f | Measurement invariance across firm-size bands | Scalar invariance across firm-size bands | -0.001 |  |  |  | configural -> metric -> scalar each hold | supported | SYNTHETIC | configural CFI=0.9959, RMSEA=0.0195; groups: Small (n=246), Medium (n=176), Large (n=176) |

## O2 Maturity profiles (GMM/LPA, K = 2-6)

| hypothesis | description | test | estimate | ci_low | ci_high | p_value | criterion | status | data_label | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| H2 | Five maturity profiles | Five-profile structure (selected K = 5) | 5.000 |  |  |  | selected K under frozen rule = 5 | supported | SYNTHETIC | selected LPA (spherical) K=5 (lowest BIC among admissible solutions); BIC=1599.7, entropy=0.947, stability ARI=0.820, smallest class=12.7%; criteria disagree: True |

## O3 Maturity -> delivery effectiveness -> performance (PLS-SEM)

| hypothesis | description | test | estimate | ci_low | ci_high | p_value | criterion | status | data_label | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| H3a | Maturity -> DELIV > 0 | a: MAT->DELIV (5,000 bootstrap) | 0.851 | 0.737 | 0.974 | 0.000 | positive, 95% CI excludes 0 | supported | SYNTHETIC | Holm-adjusted p=0; f2=1.1326766451325379; estimator=python-fallback (deviation: R/seminr unavailable); exploratory=False |
| H3b | DELIV -> PERF > 0 | b: DELIV->PERF (5,000 bootstrap) | 0.221 | 0.075 | 0.379 | 0.002 | positive, 95% CI excludes 0 | supported | SYNTHETIC | Holm-adjusted p=0.0072; f2=0.062222164844917674; estimator=python-fallback (deviation: R/seminr unavailable); exploratory=False |
| H3c | Indirect Maturity -> DELIV -> PERF > 0 | ab: indirect MAT->DELIV->PERF (5,000 bootstrap) | 0.188 | 0.067 | 0.323 | 0.002 | positive, 95% CI excludes 0 | supported | SYNTHETIC | Holm-adjusted p=0.0072; f2=n/a; estimator=python-fallback (deviation: R/seminr unavailable); exploratory=False |
| H3d | D6 strengthens Maturity -> DELIV | MATxD6->DELIV (moderation) (5,000 bootstrap) | -0.003 | -0.059 | 0.061 | 0.963 | positive, 95% CI excludes 0 | not supported | SYNTHETIC | Holm-adjusted p=0.9632; f2=8.255469552172578e-05; estimator=python-fallback (deviation: R/seminr unavailable); exploratory=False |

## O4 Benchmark against SO 2025 developers

| hypothesis | description | test | estimate | ci_low | ci_high | p_value | criterion | status | data_label | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| H4a | Higher AI use than weighted SO 2025 | Weighted comparison of ai_use (entropy balancing, Hedges g) |  |  |  |  |  | not tested (blocked) | SYNTHETIC | harmonisation not confirmed by amendment; outcome mapping missing for ['ai_use', 'ai_trust', 'productivity']; see config/harmonisation_mapping.json open_questions |
| H4b | Different AI trust | Weighted comparison of ai_trust (entropy balancing, Hedges g) |  |  |  |  |  | not tested (blocked) | SYNTHETIC | harmonisation not confirmed by amendment; outcome mapping missing for ['ai_use', 'ai_trust', 'productivity']; see config/harmonisation_mapping.json open_questions |
| H4c | Higher perceived productivity | Weighted comparison of productivity (entropy balancing, Hedges g) |  |  |  |  |  | not tested (blocked) | SYNTHETIC | harmonisation not confirmed by amendment; outcome mapping missing for ['ai_use', 'ai_trust', 'productivity']; see config/harmonisation_mapping.json open_questions |

## O5 Trust-use gap drivers (SO 2025, LightGBM + SHAP)

| hypothesis | description | test | estimate | ci_low | ci_high | p_value | criterion | status | data_label | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| H5a | Developer context predicts the trust-use gap | LightGBM out-of-fold R2 > 0 (GroupKFold by country) | 0.105 | 0.079 | 0.122 | 0.000 | R2 > 0 with 95% CI excluding 0 | supported | SO2025 | Holm-adjusted p=0; country-cluster bootstrap (1000); fixed hyperparameters, no tuning |
| H5b | LightGBM beats linear baseline | R2(LightGBM) - R2(ridge) > 0 | -0.022 | -0.028 | -0.013 | 0.000 | difference > 0 with 95% CI excluding 0 | not supported | SO2025 | Holm-adjusted p=0; country-cluster bootstrap (1000); fixed hyperparameters, no tuning |
| H5c | Same drivers in service-firm sample | Driver agreement SO 2025 vs service-firm sample |  |  |  |  |  | not tested (blocked) | SO2025 | GAMF questionnaire has no individual AI-trust item, so the gap cannot be computed in the service-firm sample |
| H5d | Drivers stable 2023-2025 | Driver stability 2023-2025 |  |  |  |  |  | not tested (data unavailable) | SO2025 | SO 2023 and 2024 files not present in dataset/ |

## Thesis tables

- Table 4.1 Sample flow: `thesis_tables/SYNTHETIC_sample_flow.md`
- Table 4.2 Reliability and convergent validity: `thesis_tables/SYNTHETIC_O1_reliability_validity.md`
- Table 4.3 CFA model fit: `thesis_tables/SYNTHETIC_O1_cfa_fit.md`
- Table 4.4 Heterotrait-monotrait ratios: `thesis_tables/SYNTHETIC_O1_htmt.md`
- Table 4.5 Measurement invariance across firm-size bands: `thesis_tables/SYNTHETIC_O1_invariance.md`
- Table 4.6 Profile model comparison: `thesis_tables/SYNTHETIC_O2_model_sweep.md`
- Table 4.7 K preferred by each criterion: `thesis_tables/SYNTHETIC_O2_criteria_preferences.md`
- Table 4.8 Profile means: `thesis_tables/SYNTHETIC_O2_profile_means.md`
- Table 4.9 PLS-SEM path estimates: `thesis_tables/SYNTHETIC_O3_paths.md`
- Table 4.10 Explanatory and predictive power: `thesis_tables/SYNTHETIC_O3_r2_q2_srmr.md`
- Table 4.11 O3 sensitivity analyses: `thesis_tables/SYNTHETIC_O3_sensitivity.md`
- Table 4.12 O4 benchmark status: `thesis_tables/SYNTHETIC_O4_status.md`
- Table 4.13 SO 2025 sample: `thesis_tables/SO2025_O5_sample_flow.md`
- Table 4.14 Trust-use gap prediction: `thesis_tables/SO2025_O5_model_performance.md`
- Table 4.15 Drivers of the trust-use gap: `thesis_tables/SO2025_O5_shap_importance_primary.md`

## Limitations

- **Data source.** No real GAMF questionnaire responses were available. O1-O3 ran on synthetic data whose relationships were programmed into the generator, so their estimates are circular by construction (e.g. near-perfect CFA fit). Real responses are required before any O1-O4 claim can be made.
- **Sample.** Firm-level analyses (O2, O3) rely on the number of participating firms; analyses below the frozen minimums are labelled exploratory.
- **Deviations.** (1) R/seminr was unavailable, so O3 estimates come from a Python re-implementation of the frozen specification (04b_pls_sem_python.py); 04_pls_sem.R is provided and must be run for the primary O3 result. (2) Q2_predict is computed at construct level (direct antecedents), not seminr's indicator-level PLSpredict. (3) factor_analyzer required a compatibility shim for scikit-learn >= 1.6 (no change to the method). All deviations are recorded in the Amendments section of analysis_plan.md.
- **Items treated as continuous.** CFA and invariance use ML on Pearson covariances; ordinal estimators (WLSMV) were not available in the Python stack.
- **Common-method and single-source bias.** Maturity and outcomes are self-reported by the same respondents; associations in O3 are not causal.
- **O4 not tested.** The questionnaire has no individual AI-trust item and its AI-use items are organization-level, so the planned SO 2025 benchmark (H4a-H4c) and the cross-sample driver check (H5c) cannot be run without an amendment designating comparable items.
- **O5 scope.** Drivers are predictive associations in SO 2025 developers, not causes; country-grouped validation guards against country leakage but not against other unobserved confounding. The untuned linear baseline outperformed LightGBM (H5b not supported). Stability across 2023-2025 (H5d) was not tested because those files were not available.
- **What the analysis cannot establish.** Causal effects of GenAI maturity on delivery or performance; representativeness of the global developer population (SO respondents are self-selected); and, in this run, anything about real service firms.
