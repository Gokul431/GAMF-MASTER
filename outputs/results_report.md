# Results Report - GenAI Adoption among Software Developers (Stack Overflow 2023-2025)

Analysis plan frozen at `380e587`; reframing pre-registered in Amendment 2 (latest plan commit `e03fae6 2026-11-29 07:18:48 +0530`). Seed 42. 57 tests logged in `outputs/results/test_log.json`, including non-significant and failed tests. All data are real public Stack Overflow survey responses (professional developers). Earlier SYNTHETIC pipeline-test outputs are separate and are not results.

"Met" means every pre-specified hypothesis was tested and reported; it does not mean the hypotheses were supported.

## Objective status

| objective | description | status | notes |
|---|---|---|---|
| RO1 | Validate developer-level AI Impact and AI Barrier scales | met | 6/6 hypotheses tested; 1 supported, 2 partially, 3 not supported |
| RO2 | Identify developer GenAI-adoption profiles | met | 1/1 hypotheses tested; 0 supported, 0 partially, 1 not supported |
| RO3 | Adoption -> perceived impact -> job satisfaction (PLS-SEM), InfoSec moderation | met | 4/4 hypotheses tested; 4 supported, 0 partially, 0 not supported |
| RO4 | Compare IT-services and product developers (entropy-balanced) | met | 3/3 hypotheses tested; 0 supported, 0 partially, 3 not supported |
| RO5 | Drivers of the AI trust-use gap and their stability 2023-2025 | met | 4/4 hypotheses tested; 2 supported, 1 partially, 1 not supported |

## RO1 Validate developer-level AI Impact and AI Barrier scales

| hypothesis | description | estimate | ci_low | ci_high | p_value | criterion | status | data | notes |
|---|---|---|---|---|---|---|---|---|---|
| H1a | Two-factor structure (EFA) | 11.000 |  |  |  | PA retains 2 AND all 13 items load >= .40, no cross-loading >= .30 | partially supported | SO2025 | parallel analysis retained 3; 11/13 items meet loading rule; failing: BAR1, BAR5 |
| H1b | CFA fit | 0.897 |  |  |  | CFI>=.90, TLI>=.90, RMSEA<=.08, SRMR<=.08 | not supported | SO2025 | chi2=2009.7, df=64, TLI=0.875, RMSEA=0.080, SRMR=0.052 |
| H1c | Reliability (alpha, CR) | 0.640 |  |  |  | alpha>=.70 and CR>.70 | not supported | SO2025 | alpha=0.628 |
| H1d | Convergent validity (AVE) | 0.236 |  |  |  | > .50 | not supported | SO2025 | min std loading=0.323 |
| H1e | Discriminant validity (HTMT) | 0.236 |  |  |  | < .85 | supported | SO2025 |  |
| H1f | Scalar invariance across org size | -0.015 |  |  |  | metric and scalar steps hold | partially supported | SO2025 | Small (n=3142), Medium (n=2083), Large (n=2497) |

## RO2 Identify developer GenAI-adoption profiles

| hypothesis | description | estimate | ci_low | ci_high | p_value | criterion | status | data | notes |
|---|---|---|---|---|---|---|---|---|---|
| H2 | Five adoption profiles | 4.000 |  |  |  | frozen rule selects K = 5 | not supported | SO2025 | GMM (full) K=4 (lowest BIC among admissible); entropy=0.931, ARI=0.782, smallest=14.2%; criteria disagree: True |

## RO3 Adoption -> perceived impact -> job satisfaction (PLS-SEM), InfoSec moderation

| hypothesis | description | estimate | ci_low | ci_high | p_value | criterion | status | data | notes |
|---|---|---|---|---|---|---|---|---|---|
| H3a | ADOPT -> IMPACT > 0 | 0.620 | 0.607 | 0.634 | 0.000 | positive, 95% CI excludes 0 | supported | SO2025 | Holm p=0; f2=0.6018806440283719 |
| H3b | IMPACT -> JOBSAT > 0 | 0.064 | 0.038 | 0.092 | 0.000 | positive, 95% CI excludes 0 | supported | SO2025 | Holm p=0; f2=0.0025794705768332933 |
| H3c | Indirect ADOPT -> IMPACT -> JOBSAT > 0 | 0.040 | 0.023 | 0.057 | 0.000 | positive, 95% CI excludes 0 | supported | SO2025 | Holm p=0; f2=n/a |
| H3d | InfoSec restrictions weaken ADOPT -> IMPACT | -0.021 | -0.037 | -0.005 | 0.010 | negative, 95% CI excludes 0 | supported | SO2025 | Holm p=0.0104; f2=0.0007073471835716054 |

## RO4 Compare IT-services and product developers (entropy-balanced)

| hypothesis | description | estimate | ci_low | ci_high | p_value | criterion | status | data | notes |
|---|---|---|---|---|---|---|---|---|---|
| H4a | Services report higher AI use | -0.043 | -0.132 | 0.044 | 0.314 | 95% CI excludes 0 (g > 0) | not supported | SO2025 | Holm p=0.942; services mean=2.685, balanced product mean=2.750; effective n product=5449; descriptive, not causal |
| H4b | Services differ in AI trust | -0.022 | -0.108 | 0.070 | 0.599 | 95% CI excludes 0 (two-sided) | not supported | SO2025 | Holm p=0.942; services mean=1.605, balanced product mean=1.631; effective n product=5382; descriptive, not causal |
| H4c | Services report higher productivity impact | -0.061 | -0.210 | 0.078 | 0.419 | 95% CI excludes 0 (g > 0) | not supported | SO2025 | Holm p=0.942; services mean=3.732, balanced product mean=3.798; effective n product=2332; descriptive, not causal |

## RO5 Drivers of the AI trust-use gap and their stability 2023-2025

| hypothesis | description | estimate | ci_low | ci_high | p_value | criterion | status | data | notes |
|---|---|---|---|---|---|---|---|---|---|
| H5a | Context predicts the trust-use gap | 0.105 | 0.079 | 0.122 | 0.000 | R2 > 0 with 95% CI excluding 0 | supported | SO2025 | Holm-adjusted p=0; country-cluster bootstrap (1000); fixed hyperparameters, no tuning |
| H5b | LightGBM beats linear baseline | -0.022 | -0.028 | -0.013 | 0.000 | difference > 0 with 95% CI excluding 0 | not supported | SO2025 | Holm-adjusted p=0; country-cluster bootstrap (1000); fixed hyperparameters, no tuning |
| H5c | Same drivers for services and product developers | 0.300 | 0.258 | 0.900 |  | rho > 0 with 95% CI excluding 0 | supported | SO2025 | n services=526, product=12804; Industry excluded (constant within groups); 100 bootstrap resamples |
| H5d | Drivers stable 2023-2025 | 0.567 |  |  |  | both comparisons meet rule | partially supported | SO2023-25 |  |

## Thesis tables (Chapter 4)

- Table 4.1 EFA loadings of the AI Impact and AI Barrier items: `outputs/tables/SO2025_RO1_efa_loadings.md`
- Table 4.2 CFA fit of the two-factor model: `outputs/tables/SO2025_RO1_cfa_fit.md`
- Table 4.3 Reliability and convergent validity: `outputs/tables/SO2025_RO1_reliability.md`
- Table 4.4 Measurement invariance across organization size: `outputs/tables/SO2025_RO1_invariance.md`
- Table 4.5 Profile model comparison (K = 2-6): `outputs/tables/SO2025_RO2_model_sweep.md`
- Table 4.6 K preferred by each criterion: `outputs/tables/SO2025_RO2_criteria_preferences.md`
- Table 4.7 Developer adoption profiles: `outputs/tables/SO2025_RO2_profile_means.md`
- Table 4.8 PLS-SEM structural paths: `outputs/tables/SO2025_RO3_paths.md`
- Table 4.9 Explanatory and predictive power: `outputs/tables/SO2025_RO3_r2_q2_srmr.md`
- Table 4.10 IT-services vs product developers: `outputs/tables/SO2025_RO4_benchmark.md`
- Table 4.11 Predicting the trust-use gap: `outputs/tables/SO2025_O5_model_performance.md`
- Table 4.12 Drivers of the trust-use gap (SO 2025): `outputs/tables/SO2025_O5_shap_importance_primary.md`
- Table 4.13 Driver agreement: services vs product developers: `outputs/tables/SO2025_RO5_H5c_driver_agreement.md`
- Table 4.14 Trust-use gap 2023-2025: `outputs/tables/SO2023-25_RO5_H5d_gap_trend.md`
- Table 4.15 Stability of gap drivers across years: `outputs/tables/SO2023-25_RO5_H5d_stability.md`
- Table 4.16 AI use and trust among users, 2023-2025 (POST-HOC): `outputs/tables/SO2023-25_RO5_posthoc_users_only_trust.md`

## Deviations

- PLS-SEM estimated with the Python implementation (R/seminr unavailable, Amendment 1); Q2_predict at construct level.
- H5c: `Industry` excluded from the group models because it is constant within each group by construction (it defines the groups).
- RO4 bootstrap resamples the balanced product group with fixed entropy-balancing weights (weights not re-estimated per resample).
- RO1 invariance and CFA use ML on Pearson covariances of 5-point items (ordinal estimators unavailable in the Python stack).

## Limitations

- **Data source.** Stack Overflow respondents are self-selected and over-represent engaged users of the site; results do not generalize to all developers or to organizations.
- **Level of analysis.** All findings are about individual developers. They do not test the organizational GAMF framework, whose seven dimensions and five levels remain a conceptual contribution for future validation (original O1-O4, untested).
- **Measures.** Constructs were built from existing survey items, not designed for this study. The impact items were asked only of AI-agent users (about 10,000 respondents), the barrier items mix distinct concerns, job satisfaction is a single item, and all measures are self-reported.
- **Causality.** The data are cross-sectional and observational. PLS-SEM paths, RO4 group differences and SHAP drivers are associations, not causal effects. Entropy balancing removes only the listed covariate differences.
- **Year comparability.** The 2023/2024 surveys ask about AI use without frequency, so the cross-year gap uses a coarser use measure, and predictor categories differ slightly between years. In 2024 the trust question was answered only by AI users (mean harmonised use = 1.00), so the pre-registered 2024 gap (0.49) is not comparable with 2023/2025; a post-hoc users-only comparison (Table 4.16) is reported and labelled as such. H5d driver comparisons for 2024 are affected in the same way.
- **Services definition.** 'IT services' is proxied by Industry = 'Computer Systems Design and Services' (n = 615 professionals); misclassification is possible.
- **Disclosure.** Before Amendment 2, the analyst had seen the original O5 results and marginal frequencies of the reframed variables (listed in the amendment), but no relationships among the RO1-RO4 variables.
- **What this analysis cannot establish.** Organizational maturity, project delivery effectiveness, organizational performance, or any causal effect of GenAI adoption.

