# GAMF Empirical Analysis Plan (pre-specified)

**Status:** FROZEN at the commit that adds this file. The text below is not edited after that commit.
Any later change is added only in the *Amendments* section at the end, dated, with its reason, and the
original text stays visible. Results are reported for every hypothesis listed here, whether or not it is
supported.

**Random seed:** `42` for every random step (sample split, bootstraps, cross-validation folds, model fitting).

**Significance:** two-sided α = 0.05 unless a hypothesis states a direction, in which case the 95%
percentile bootstrap / confidence interval must exclude 0 in the stated direction. Within each objective,
p-values of the confirmatory hypotheses are Holm-adjusted; both raw and adjusted values are reported.

---

## 0. Data sources

| Source | Role | Location (raw, read-only) |
|---|---|---|
| GAMF company questionnaire responses (Q01–Q54) | O1, O2, O3, O4, O5 (cross-sample check) | `data/raw/` — **not yet available**; codebook `dataset/GAMF_Company_Survey_Questionnaire.csv` |
| Stack Overflow Developer Survey 2025 (official release) | O4, O5 | `data/raw/so2025/` (copied from `dataset/Stack/`) |
| Stack Overflow 2024 and 2023 | O5 stability check only | not available at freeze |

**Pipeline verification run.** Until real GAMF responses exist, the pipeline is executed on data produced by
the project's synthetic generator (`src/gamf/data/synthetic.py`, seed 42). Every output of that run carries the
prefix `SYNTHETIC_` and the word SYNTHETIC in every table. Such outputs are software tests; they are not
results of this plan and must not be reported as findings.

---

## 1. Variable definitions and item-to-construct mapping (from the codebook)

| Construct | Items | Scale |
|---|---|---|
| D1 Strategy and Leadership | Q07–Q10 | 1–5 maturity; "Not sure / Not applicable" = missing |
| D2 Tooling and Integration | Q11–Q14 | same |
| D3 Data and Knowledge Readiness | Q15–Q18 | same |
| D4 Skills and Culture | Q19–Q22 | same |
| D5 GenAI Across the SDLC | Q23–Q27 | same |
| D6 Governance and Responsible AI | Q28–Q32 | same |
| D7 Measurement of Value | Q33–Q36 | same |
| DELIV Delivery effectiveness | Q37–Q42 | 1–5 agreement |
| PERF Organizational performance | Q43–Q48 | 1–5 agreement |
| Role | Q01 | categorical |
| Experience | Q02 | ordered bands |
| Firm size | Q04 | ordered bands; collapsed for invariance to Small (1–50, 51–200), Medium (201–500, 501–1,000), Large (1,001–5,000, More than 5,000) |
| Firm identifier | firm ID column of the export | grouping variable |

Construct score = mean of the available items, computed only when at least 50% of the construct's items are
present; otherwise missing. Firm-level score = mean of the firm's valid respondents. ICC(1) and ICC(2) are
reported for every construct as a description of agreement within firms.

Stack Overflow 2025 (from `survey_results_schema.csv`):

| Variable | Column | Coding |
|---|---|---|
| AI use | `AISelect` | daily = 4, weekly = 3, monthly or infrequently = 2, "No, but I plan to soon" = 1, "No, and I don't plan to" = 0; divided by 4 |
| AI trust | `AIAcc` | highly trust = 4, somewhat trust = 3, neither = 2, somewhat distrust = 1, highly distrust = 0; divided by 4 |
| Trust–use gap | derived | `use − trust`, range −1 to 1 (positive = uses AI more than trusts it) |
| Country | `Country` | grouping variable for cross-validation |

---

## 2. Exclusion and missing-data rules (GAMF responses)

Applied in this order; every exclusion is logged with its reason in `results/*exclusion_log.csv`.

1. Duplicate response ID → keep first occurrence.
2. More than 50% of Q07–Q48 missing → excluded.
3. Careless responding: longest run of identical consecutive answers across Q07–Q48 ≥ 20, **or** all
   answered Q07–Q48 identical → excluded.
4. No other respondent, item or variable is dropped after results are seen.

For EFA/CFA (which need complete item vectors), a missing item is replaced by the respondent's mean of the
other items of the same construct when ≥ 50% of that construct's items are present; respondents still
incomplete are excluded from that analysis only (count reported).

Stack Overflow: O5 uses respondents with `MainBranch = "I am a developer by profession"` and non-missing
`AISelect` and `AIAcc`. Missing predictor values are left missing (LightGBM handles them natively; for the
linear baseline, numeric → median, categorical → "Missing" category).

---

## 3. Minimum sample sizes

| Analysis | Minimum | If not met |
|---|---|---|
| O1 EFA half / CFA half | 200 respondents each | reported as exploratory |
| O1 invariance | 100 respondents per size band | that band is merged with its neighbour; if still < 100, invariance is exploratory |
| O2 profiles | 100 firms | exploratory |
| O3 PLS-SEM (firm level) | 100 firms | exploratory |
| O4 benchmark | 100 GAMF respondents | exploratory |

---

## 4. Objectives, hypotheses, tests and decision rules

### O1 Instrument validation (respondent level)

Split: firms randomly allocated 50/50 (seed 42) to an EFA half and a CFA half, so no firm appears in both.

| ID | Hypothesis | Test | Decision rule |
|---|---|---|---|
| H1a | The 30 maturity items have a 7-factor structure | EFA half: KMO, Bartlett; Horn's parallel analysis (100 random sets, 95th percentile); 7-factor minres EFA, oblimin rotation | Supported if parallel analysis retains 7 factors **and** every item loads ≥ 0.40 on its intended factor with no cross-loading ≥ 0.30 |
| H1b | The 7-factor CFA model fits | CFA half: 7 correlated factors, ML | Supported if CFI ≥ 0.90, TLI ≥ 0.90, RMSEA ≤ 0.08, SRMR ≤ 0.08 (good fit additionally reported at 0.95 / 0.95 / 0.06 / 0.08) |
| H1c | Internal consistency | CFA half: Cronbach's α and composite reliability per construct | Supported for a construct if α ≥ 0.70 and CR > 0.70 |
| H1d | Convergent validity | CFA half: AVE | Supported for a construct if AVE > 0.50 |
| H1e | Discriminant validity | CFA half: HTMT for all construct pairs | Supported if every HTMT < 0.85; all pairs ≥ 0.85 are listed with their values |
| H1f | Measurement invariance across firm-size bands | Full sample, multigroup CFA: configural → metric (equal loadings) → scalar (equal loadings and intercepts) | Each step holds if ΔCFI ≥ −0.010 and ΔRMSEA ≤ +0.015 versus the previous step |

Constructs for H1c–H1e: D1–D7 (confirmatory); DELIV and PERF are reported alongside (needed for O3).
Estimation note: items are treated as continuous (ML on Pearson covariances).

### O2 Maturity profiles (firm level, D1–D7 standardized)

Models for K = 2 … 6: Gaussian mixtures with full and tied covariance; latent profile analysis
(diagonal and spherical covariance); k-means for comparison.

| ID | Hypothesis | Decision rule |
|---|---|---|
| H2 | Firms form five maturity profiles (the GAMF five-level structure) | Selection rule: among solutions with entropy R² ≥ 0.80, mean bootstrap ARI ≥ 0.75 (100 resamples) and smallest class ≥ 5% of firms, choose the lowest BIC. H2 supported only if the selected K = 5. The K preferred by each criterion alone (BIC, entropy, stability) is reported, and any disagreement is shown. |

k-means is compared on silhouette, Davies–Bouldin and ARI against the selected solution.

### O3 Maturity and outcomes (PLS-SEM, firm level; seminr in R)

Model: Maturity → DELIV → PERF, Maturity → PERF (direct), D6 → DELIV, Maturity × D6 → DELIV.
Maturity is a higher-order construct (two-stage approach) formed from D1–D5 and D7; D6 is excluded from
Maturity because it is the moderator. Lower-order constructs are reflective (Mode A). Interaction: two-stage
approach. Bootstrap: 5,000 resamples, percentile 95% CI, seed 42.

| ID | Hypothesis | Decision rule |
|---|---|---|
| H3a | Maturity increases DELIV (a > 0) | 95% CI of a excludes 0 and a > 0 |
| H3b | DELIV increases PERF (b > 0) | 95% CI of b excludes 0 and b > 0 |
| H3c | DELIV mediates Maturity → PERF (ab > 0) | 95% CI of a·b excludes 0 and a·b > 0 |
| H3d | D6 strengthens Maturity → DELIV (interaction > 0) | 95% CI of the interaction excludes 0 and it is > 0 |

Also reported: c′ (direct), R², f² (0.02 / 0.15 / 0.35 = small / medium / large), Q²_predict (10-fold,
10 repetitions; > 0 = predictive relevance), SRMR (< 0.08 = acceptable fit).
Sensitivity (not confirmatory): Maturity including D6; respondent-level estimation.

### O4 Benchmark against the global developer population

Compare GAMF respondents with SO 2025 professional developers on AI use, AI trust and perceived
productivity, after reweighting SO 2025 by entropy balancing to the GAMF distribution of role and
experience. Effect size: Hedges' g with 2,000-resample bootstrap 95% CI, plus difference in proportions for
the top category. Matching is descriptive and is not interpreted causally.

| ID | Hypothesis | Decision rule |
|---|---|---|
| H4a | Service-firm respondents report higher AI use than weighted SO 2025 | 95% CI of g excludes 0 and g > 0 |
| H4b | Service-firm respondents report different AI trust | 95% CI of g excludes 0 |
| H4c | Service-firm respondents report higher perceived productivity | 95% CI of g excludes 0 and g > 0 |

**Not specified at freeze (blocking):** the GAMF questionnaire has no item measuring individual trust in
AI output, its AI-use items (Q51, Q52) are organization-level while `AISelect` is individual, and the
productivity comparison item has not been designated. Role and experience harmonisation is proposed in
`config/harmonisation_mapping.json` with `"confirmed": false`. O4 will not be run until a dated amendment
confirms these mappings; H4b is untestable with the current instrument unless an item is designated.

### O5 Trust–use gap drivers (SO 2025)

Outcome: gap = use − trust (section 1). Predictors (primary set, fixed): `Age`, `EdLevel`, `WorkExp`,
`YearsCode`, `DevType`, `OrgSize`, `ICorPM`, `RemoteWork`, `Industry`, `LearnCodeAI`. AI-attitude and
AI-use items are excluded from the primary set to avoid predicting the gap with near-copies of its parts.
Exploratory set (reported separately, labelled exploratory): primary + `AIThreat`, `AIComplex`, `AIAgents`.

Model: LightGBM with fixed hyperparameters (500 trees, learning rate 0.05, 31 leaves, min 50 samples per
leaf, row and column subsampling 0.8, seed 42); no tuning. Validation: 5-fold GroupKFold by `Country`.
Baselines: mean predictor; ridge regression on one-hot features (α = 1.0). Explanation: TreeSHAP mean
|SHAP| per original variable (one-hot columns summed).

| ID | Hypothesis | Decision rule |
|---|---|---|
| H5a | Developer context predicts the trust–use gap | Out-of-fold R² of LightGBM > 0 with country-cluster bootstrap 95% CI (1,000 resamples) excluding 0 |
| H5b | LightGBM predicts better than the linear baseline | 95% CI of R²(LightGBM) − R²(ridge) excludes 0 and is > 0 |
| H5c | The same top drivers appear in the service-firm sample | Spearman correlation of driver importances across samples > 0 with CI excluding 0 — **blocked: requires a GAMF trust item (see O4)** |
| H5d | Drivers are stable across 2023–2025 | Top-5 overlap ≥ 3 of 5 and Spearman ρ of importances ≥ 0.60 — **not testable: 2023/2024 files not available** |

---

## 5. Outputs

`results/` one CSV per table plus `results/*test_log.json` listing every test run (including failed and
non-significant ones); `thesis_tables/` formatted tables with title and description; `results_report.md`
with every hypothesis and its status (supported / partially supported / not supported / not tested).

---

## Amendments

*None at freeze.*

### Amendment 1 - 2026-11-24 (recorded after the freeze, before any real survey data exist)

Deviations from the frozen text, with reasons. The original specification above is unchanged and remains the
primary specification.

1. **O3 estimator.** R is not installed on the analysis machine, so `seminr` cannot be run. `src/04_pls_sem.R`
   implements the frozen specification for later execution; for the pipeline test, O3 is estimated with a
   Python re-implementation of the same model (`src/04b_pls_sem_python.py`: Mode A, path weighting, disjoint
   two-stage higher-order construct, two-stage interaction, 5,000-resample bootstrap, seed 42). Outputs are
   labelled `estimator = python-fallback`. When R is available, the seminr results are primary and both are
   reported.
2. **Q2_predict.** The Python fallback computes Q2_predict at construct level with the direct-antecedent
   technique (10 folds x 10 repetitions) instead of seminr's indicator-level PLSpredict. Reason: indicator-level
   prediction requires the seminr implementation. The seminr script reports the indicator-level version.
3. **SRMR.** Computed for the saturated stage-2 model (interaction term excluded), as the plan did not specify
   which SRMR variant; this is the common reporting convention.
4. **Invariance estimator.** semopy cannot constrain parameters across groups, so configural/metric/scalar
   models are fitted with `src/gamf/analysis/cfa.py` (ML with mean structure, lavaan conventions). Its
   single-group fit was checked against semopy (chi-square 392.62 vs 392.63, df 384, identical CFI/TLI/RMSEA).
   No change to the decision rules.
5. **Pipeline-test data.** The test run uses the project generator aligned with the 54-item codebook. A
   100-column file supplied during the session (`synthetic_survey_raw.csv`, every row flagged
   `is_synthetic = True`, containing the generator's `true_latent_stratum`) was not used because its layout does
   not match the codebook and it is synthetic.

No threshold, variable or hypothesis was changed.

### Amendment 2 - 2026-11-24 - Reframing to developer-level analysis of Stack Overflow data (Option A)

**Reason.** No real GAMF questionnaire responses exist and none can be collected within the thesis timeline.
With the researcher's agreement, the empirical chapter is reframed to the individual-developer level using
the Stack Overflow Developer Surveys. GAMF (the seven dimensions, five levels and the 54-item instrument) is
reported as a conceptual framework and instrument for future validation; the original O1-O4 hypotheses
(section 4) are **not tested** and remain specified for future work. Original text above is unchanged.

**Disclosure of what was seen before this amendment.** (a) Results of the original O5 H5a/H5b on SO 2025
(LightGBM OOF R2 = 0.105; ridge 0.127; top driver LearnCodeAI). (b) Marginal frequencies only (no
relationships between variables) of SO 2025 AITool, AIAgentImpact, AIAgentChallenges, JobSat, AIFrustration,
Industry, OrgSize, AISelect, AIAcc, AISent, AIAgents, LearnCodeAI. (c) Column names and marginal frequencies
of AISelect, AIAcc, AIBen and AISent in SO 2023/2024. No bivariate or multivariate analysis of the new
RO1-RO4 variables was run before this amendment was committed.

**Data.** SO 2025 (primary), SO 2024 and SO 2023 (RO5 stability only), copied read-only to data/raw/.
Sample: `MainBranch = "I am a developer by profession"`. Seed 42.

**Codebook facts used.** The trust item ("How much do you trust the accuracy of the output from AI tools…")
is `AIBen` in 2023 and `AIAcc` in 2024/2025. In 2023/2024 `AISelect` is Yes / No-plan / No-never (no
frequency). Matrix questions (AITool, AIAgentImpact, AIAgentChallenges) store, per response-level column,
the list of statements given that level; they are reshaped to one column per statement.

**Variable coding (SO 2025).**
- USE: AISelect daily 4, weekly 3, monthly/infrequently 2, plan soon 1, don't plan 0.
- TRUST: AIAcc highly trust 4 … highly distrust 0. SENT: AISent very favorable 4 … very unfavorable 0
  ("Unsure" = missing).
- AGENT: AIAgents daily 4, weekly 3, monthly/infrequently 2, copilot/autocomplete only 1, plan / don't plan 0.
- SDLC depth: over all AITool tasks, (2 x "Currently mostly AI" + 1 x "Currently partially AI") / (2 x number
  of tasks), range 0-1.
- IMPACT items (7): AIAgentImpact statements (write-in excluded), Strongly disagree 1 … Strongly agree 5.
- BARRIER items (6): AIAgentChallenges statements (write-in excluded), same 1-5 coding. INFOSEC = the
  statement "My company's IT and/or InfoSec teams have strict rules…".
- JOBSAT: JobSat 0-10. Org-size bands: Small (<20, 20-99), Medium (100-499, 500-999), Large (1,000+);
  freelancers and "I don't know" excluded from invariance.
- Services group: Industry = "Computer Systems Design and Services"; product group: Industry =
  "Software Development".

**Reframed objectives, hypotheses and decision rules** (thresholds identical to section 4).

RO1 Instrument validation of two developer-level scales (IMPACT 7 items, BARRIER 6 items), respondents with
all 13 items answered; random 50/50 split (seed 42).
- H1a two-factor structure: parallel analysis retains 2 factors AND every item loads >= .40 on its intended
  factor with no cross-loading >= .30 (EFA half, minres, oblimin).
- H1b CFA (2 correlated factors, ML) fit: CFI >= .90, TLI >= .90, RMSEA <= .08, SRMR <= .08 (CFA half).
- H1c alpha >= .70 and CR > .70 per scale. H1d AVE > .50 per scale. H1e HTMT < .85.
- H1f scalar invariance across org-size bands (dCFI >= -.010, dRMSEA <= .015 per step; full sample).

RO2 Developer GenAI-adoption profiles. Indicators (standardized): USE, SDLC depth, AGENT, TRUST, SENT;
respondents with all five. GMM (full, tied) and LPA (diag, spherical), K = 2-6; k-means comparison.
- H2: five profiles. Same selection rule as O2 (entropy R2 >= .80, mean bootstrap ARI >= .75, smallest class
  >= 5%, then lowest BIC); bootstrap resamples reduced to 50 because n > 20,000 (pre-specified).
  Criterion-specific preferred K reported. Profiles are described on IMPACT, JOBSAT and the gap (descriptive).

RO3 Adoption, perceived impact and job satisfaction (PLS-SEM, developer level; respondents with all
indicators). ADOPT (Mode A: USE, SDLC depth, AGENT) -> IMPACT (7 items) -> JOBSAT (single item);
ADOPT -> JOBSAT direct; INFOSEC (single item) -> IMPACT; ADOPT x INFOSEC -> IMPACT (two-stage).
5,000 bootstrap resamples, percentile 95% CI.
- H3a ADOPT -> IMPACT > 0. H3b IMPACT -> JOBSAT > 0. H3c indirect ADOPT -> IMPACT -> JOBSAT > 0.
- H3d INFOSEC restrictions weaken ADOPT -> IMPACT (interaction < 0, CI excludes 0).
Also R2, f2, construct-level Q2_predict (10-fold x 10), SRMR. Estimated with the Python PLS implementation
(R unavailable; see Amendment 1).

RO4 Services vs product developers. Product group reweighted by entropy balancing to the services group on
DevType (top 10 + Other), WorkExp band (1-3, 4-6, 7-10, 11-20, 21+) and org-size band (incl. freelancer /
unknown). Hedges' g, 2,000-resample bootstrap 95% CI. Descriptive comparison, not causal.
- H4a services developers report higher AI USE (g > 0). H4b different TRUST (two-sided).
- H4c higher perceived productivity (IMPACT item "AI agents have increased my productivity", agent users;
  balancing repeated within that subsample) (g > 0).
Also reported (descriptive): SDLC depth, AGENT, gap.

RO5 Trust-use gap. H5a/H5b as originally specified (already run, unchanged).
- H5c (reframed): drivers agree between services and product developers: LightGBM (primary predictors,
  fixed hyperparameters) fitted separately per group; Spearman correlation of mean |SHAP| importances > 0
  with bootstrap 95% CI (100 resamples) excluding 0.
- H5d stability 2023-2025: harmonised gap = USE_h - TRUST (USE_h: any "Yes" = 1, plan = 0.5, never = 0;
  TRUST 0-1 from AIBen 2023 / AIAcc 2024-25). Common predictors: Age, EdLevel, WorkExp, YearsCode, DevType,
  OrgSize, ICorPM, RemoteWork, Industry. Supported if, for both 2023-2025 and 2024-2025, top-5 SHAP overlap
  >= 3 of 5 AND Spearman rho of importances >= 0.60. Mean harmonised gap by year reported with 95% CI.

Holm adjustment within each objective. All outputs labelled with their data source (SO2025 / SO2023-25).

### Amendment 3 - 2026-11-24 - GAMF expert-panel validation study (Option C)

**Reason.** The researcher wants the thesis to keep GAMF as its central contribution. Organization-level
survey data cannot be collected in the thesis timeline, but a panel of 10-15 practitioners can be. This
amendment adds a pre-registered expert-panel study that tests the *content validity* of GAMF (dimensions,
items, level descriptors) and derives *expert-based Fuzzy AHP weights* for the seven dimensions. It is
committed before any expert has been contacted and before any expert data exist. Nothing above is changed.

**What this study can and cannot establish.** It can establish whether experts judge the dimensions, items
and levels to be relevant, clear and well ordered, and how they weight the dimensions. It cannot establish
that organizations' maturity scores have the proposed structure, that maturity predicts delivery or
performance, or any causal effect. Original O1 (factor structure), the entropy weights, the hybrid index,
the clustered levels, O4-O7 (outcome links, causal effect, recommender, fsQCA, case studies) remain
**not tested** and are reported as such.

**Panel and eligibility.** Target 12-15 experts, purposive sampling (researcher's and supervisor's
professional networks, LinkedIn). Eligible if (a) at least 5 years of software-industry experience and
(b) a current or recent role in which they use GenAI in software teams or decide on its adoption (e.g.
senior engineer, architect, team lead, engineering manager, CTO, AI/ML engineer). Eligibility is checked
from Part A before analysis; ineligible responses are excluded and counted. Participation is voluntary,
anonymous to readers (expert codes E01...), with informed consent; no company names are recorded. Single
round; one revision request for inconsistent pairwise judgments (below).

**Instrument** (`expert_panel/`, one workbook per expert).
- Part A profile: role, years of experience, organization size band, sector, GenAI involvement, consent.
- Part B dimension relevance: each of the 7 dimensions rated 1 not relevant, 2 somewhat relevant,
  3 quite relevant, 4 highly relevant to GenAI adoption maturity in software organizations.
- Part C items (Q07-Q36): relevance to its dimension (same 1-4 scale) and clarity (1 not clear ... 4 very clear).
- Part D levels: each of the 5 level descriptors rated for how well it describes that stage (1-4), plus
  "The five levels are correctly ordered and distinct" (Yes / No) and "Is any important dimension missing?"
  (open).
- Part E Fuzzy AHP: the 21 pairwise comparisons of D1-D7 on the Saaty 1-9 scale (which is more important
  for GenAI adoption maturity, and by how much).
- Part F open comments.

**Analysis and decision rules** (label `EXPERT`; seed 42). Decisions are made only if at least 8 eligible
experts complete Parts B-D (Fuzzy AHP decisions: at least 6 consistent experts); otherwise every EH below
is reported as "not tested (data unavailable)" with descriptives only.
- Content validity: I-CVI = share of experts rating 3 or 4; modified kappa k* = (I-CVI - Pc)/(1 - Pc),
  Pc = C(N, A) 0.5^N (Polit, Beck & Owen 2007). Item decision (descriptive): I-CVI >= .78 retain,
  .70-.77 revise, < .70 candidate for removal. S-CVI/Ave = mean I-CVI; S-CVI/UA = share of items with
  universal agreement.
- EH1 dimension relevance: supported if all 7 dimensions have I-CVI >= .78; partially supported if 5-6;
  not supported if <= 4.
- EH2 item relevance: supported if S-CVI/Ave (30 items) >= .90; partially supported if .80-.89; not
  supported if < .80.
- EH3 item clarity: supported if >= 80% of items have clarity I-CVI >= .78; partially supported if 60-79%;
  not supported if < 60%.
- EH4 maturity levels: supported if all 5 descriptors have I-CVI >= .78 AND >= 80% of experts answer
  "correctly ordered and distinct" = Yes; partially supported if at least one of the two conditions holds
  for >= 3 descriptors / >= 60% Yes; otherwise not supported.
- EH5 judgment consistency: experts with Saaty CR >= .10 are shown their three most inconsistent pairs and
  asked once to revise; the revised form replaces the original (both kept in data/raw and logged). Experts
  still at CR >= .10 are excluded from the primary weights. Supported if >= 70% of eligible experts are
  consistent AND the aggregated matrix has CR < .10; partially supported if only one holds.
- EH6 panel agreement: Kendall's W on the experts' crisp priority vectors. Supported if p < .05 and
  W >= .30; partially supported if p < .05 and W < .30; not supported if p >= .05.
- EH7 weighting matters: Fuzzy AHP weights (Buckley geometric-mean aggregation of TFNs, k -> (k-1, k, k+1),
  centre-of-area defuzzification) with 95% CIs from 2,000 bootstrap resamples of experts. Supported if at
  least one dimension's CI excludes equal weight 1/7; otherwise not supported (equal weights are then
  defensible).
- Sensitivity (descriptive): including inconsistent experts; crisp eigenvector AHP; leave-one-expert-out
  range of each weight and of the rank order.
- Open answers: summarized descriptively (themes with counts); quoted only with consent.

**Use of the results.** Items or levels flagged "revise"/"remove" lead to a documented GAMF v1.1 change log
in the thesis; the weights reported are for the dimensions as rated (v1.0). The panel weights are the
expert-based component of the hybrid index; the entropy component and the index itself still require
organization data and remain untested. The thesis states, per original objective, what was tested by the
Stack Overflow analysis, what by the expert panel, and what was not tested.

### Amendment 4 - 2026-11-29 - Repository reorganisation (administrative; no analytic change)

**Reason.** Folders were renamed to a standard research-repository layout. No hypothesis, variable, sample,
decision rule, threshold or seed changes, and no analysis was re-run because of this amendment. Paths named in the
text above refer to the old locations; they map as follows.

| Old path (used above) | New path |
|---|---|
| `dataset/GAMF_Company_Survey_Questionnaire.csv` | `instruments/gamf_questionnaire/GAMF_Company_Survey_Questionnaire.csv` |
| `dataset/Stack/` | `data/external/stackoverflow_2025/` |
| `dataset/developer survey 2023/`, `dataset/developer survey 2024/` | `data/external/stackoverflow_2023/`, `data/external/stackoverflow_2024/` |
| `results/` | `outputs/results/` |
| `thesis_tables/` | `outputs/tables/` |
| `results_report.md` | `outputs/results_report.md` |
| `expert_panel/` (Amendment 3 instrument) | `instruments/expert_panel/` |
| SYNTHETIC pipeline-test outputs | `tests/outputs_SYNTHETIC/` |

`data/raw/` and `data/processed/` are unchanged. The file contents of the official Stack Overflow releases are
unchanged (SHA-256 values in `outputs/results/provenance_official_sources.csv`); only the two survey-instrument PDFs
were renamed to `so_survey_2024.pdf` and `so_survey_2025.pdf`.
