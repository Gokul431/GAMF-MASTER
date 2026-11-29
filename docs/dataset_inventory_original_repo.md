# Dataset Inventory, Quality Audit, and GAMF Alignment Report

*Generated (Read-Only Audit): 2026-11-11 11:11:55*

## 1. Directory Structure & Format Inventory
- **Total Datasets Inspected:** 3
- **Unreadable / Corrupted Files:** 0

### Directory: `dataset//kaggle/`
- `ai_company_adoption.csv (.csv)`

### Directory: `dataset//stackoverflow`
- `results.csv (.csv)`
- `schema.csv (.csv)`

## 2. Dataset Overview & Granularity Summary
| Dataset | Rows | Cols | Missing % | Duplicate Rows | Date Range(s) | Entity Granularity |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `dataset\kaggle\ai_company_adoption.csv` | 150000 | 43 | 0.0% | 0 | survey_year: 2023-01-01 to 2026-12-31; company_founding_year: 1990-01-01 to 2022-12-31 | Mixed / Hierarchical (Individual within Organization) |
| `dataset\stackoverflow\results.csv` | 49190 | 172 | 52.45% | 0 | None verified | Mixed / Hierarchical (Individual within Organization) |
| `dataset\stackoverflow\schema.csv` | 139 | 6 | 21.58% | 0 | None verified | Unclassified / Aggregated / System-Level |

## 3. Contributions to the Seven GAMF Dimensions
*Note: Columns are mapped only after verifying non-null empirical values match expected semantic types (Rule 7).*
### Dimension_1_Temporal_Continuity
- `dataset\kaggle\ai_company_adoption.csv`: `survey_year` (datetime), `company_founding_year` (datetime), `years_using_ai` (numeric), `time_saved_per_week` (numeric), `jobs_created` (numeric)
- `dataset\stackoverflow\results.csv`: `YearsCode` (numeric), `ConvertedCompYearly` (numeric)

### Dimension_2_Entity_Granularity
- **Gap Alert:** No dataset provides verified columns for this dimension.

### Dimension_3_Behavioral_Activity
- `dataset\kaggle\ai_company_adoption.csv`: `employee_satisfaction_score` (numeric), `customer_satisfaction` (numeric)
- `dataset\stackoverflow\results.csv`: `DevType` (categorical), `SO_Actions_1` (numeric), `SO_Actions_16` (numeric), `SO_Actions_3` (numeric), `SO_Actions_4` (numeric), `SO_Actions_5` (numeric), `SO_Actions_6` (numeric), `SO_Actions_9` (numeric), `SO_Actions_7` (numeric), `SO_Actions_10` (numeric), `SO_Actions_15` (numeric), `SO_Actions_15_TEXT` (string)
- `dataset\stackoverflow\schema.csv`: `type` (categorical)

### Dimension_4_Performance_Metrics
- `dataset\kaggle\ai_company_adoption.csv`: `annual_revenue_usd_millions` (numeric), `ai_maturity_score` (numeric), `regulatory_compliance_score` (numeric), `ai_risk_management_score` (numeric), `employee_satisfaction_score` (numeric), `revenue_growth_percent` (numeric), `cost_reduction_percent` (numeric), `innovation_score` (numeric)

### Dimension_5_Network_Relational
- **Gap Alert:** No dataset provides verified columns for this dimension.

### Dimension_6_Contextual_Attributes
- `dataset\kaggle\ai_company_adoption.csv`: `country` (categorical), `region` (categorical), `industry` (categorical)
- `dataset\stackoverflow\results.csv`: `Industry` (categorical), `NewRole` (categorical), `Country` (categorical)

### Dimension_7_Governance_Compliance
- `dataset\kaggle\ai_company_adoption.csv`: `regulatory_compliance_score` (numeric), `ai_risk_management_score` (numeric)

## 4. Algorithm Readiness & Datasets Insufficient for Standalone Objectives
| Dataset | Algorithm_1_TimeSeries_Forecasting | Algorithm_2_Entity_Clustering | Algorithm_3_Graph_Topology_Analysis | Algorithm_4_Behavioral_Sequence_Modeling | Algorithm_5_Anomaly_Risk_Detection |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dataset\kaggle\ai_company_adoption.csv` | PASS | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | PASS |
| `dataset\stackoverflow\results.csv` | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT |
| `dataset\stackoverflow\schema.csv` | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT | INSUFFICIENT |

### Detailed Standalone Limitations (Rule 6)
#### `dataset\kaggle\ai_company_adoption.csv`
- **Algorithm_2_Entity_Clustering**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity).
- **Algorithm_3_Graph_Topology_Analysis**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity, Dimension_5_Network_Relational).
- **Algorithm_4_Behavioral_Sequence_Modeling**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity).

#### `dataset\stackoverflow\results.csv`
- **Algorithm_1_TimeSeries_Forecasting**: Cannot independently support (Missing verified dimensions: Dimension_4_Performance_Metrics).
- **Algorithm_2_Entity_Clustering**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity, Dimension_4_Performance_Metrics).
- **Algorithm_3_Graph_Topology_Analysis**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity, Dimension_5_Network_Relational).
- **Algorithm_4_Behavioral_Sequence_Modeling**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity).
- **Algorithm_5_Anomaly_Risk_Detection**: Cannot independently support (Missing verified dimensions: Dimension_4_Performance_Metrics, Dimension_7_Governance_Compliance).

#### `dataset\stackoverflow\schema.csv`
- **Algorithm_1_TimeSeries_Forecasting**: Cannot independently support (Missing verified dimensions: Dimension_1_Temporal_Continuity, Dimension_4_Performance_Metrics).
- **Algorithm_2_Entity_Clustering**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity, Dimension_4_Performance_Metrics, Dimension_6_Contextual_Attributes).
- **Algorithm_3_Graph_Topology_Analysis**: Cannot independently support (Missing verified dimensions: Dimension_2_Entity_Granularity, Dimension_5_Network_Relational).
- **Algorithm_4_Behavioral_Sequence_Modeling**: Cannot independently support (Missing verified dimensions: Dimension_1_Temporal_Continuity, Dimension_2_Entity_Granularity).
- **Algorithm_5_Anomaly_Risk_Detection**: Cannot independently support (Missing verified dimensions: Dimension_4_Performance_Metrics, Dimension_7_Governance_Compliance).

## 5. Overlapping Datasets, Duplicates & Schema Linkages
- No significant schema overlaps or duplicate datasets detected across directories.

## 6. Per-Dataset Schema, Data-Quality Audit & Preprocessing Plan
### Dataset: `dataset\kaggle\ai_company_adoption.csv`
- **Source Directory:** `dataset//kaggle/`
- **Records:** 150000 | **Columns:** 43 | **Missing Cells:** 0 (0.0%)
- **Granularity Classification:** **Mixed / Hierarchical (Individual within Organization)** (Contains both individual (company_age, ai_risk_management_score, ai_adoption_stage, company_age_group, remote_work_percentage, ai_budget_percentage) and organizational (annual_revenue_usd_millions, company_id) fields.)

**Data-Quality Findings & Name-vs-Content Discrepancies:**
- Name-Content Mismatch (Rule 7): `company_id` name implies **Dimension_2_Entity_Granularity**, but actual content type is `categorical` (expected ['id', 'string', 'numeric']).
- Name-Content Mismatch (Rule 7): `survey_source` name implies **Dimension_5_Network_Relational**, but actual content type is `categorical` (expected ['id', 'string', 'numeric']).

**Recommended Preprocessing Steps:**
- Standard type validation and schema enforcement.

**Column Schema & Empirical Verification:**

| Column Name | Pandas Dtype | Verified Semantic Type | Missing % | Unique Values | Verification Flags |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `response_id` | `int64` | `numeric` | 0.0% | 150000 | OK |
| `company_id` | `str` | `categorical` | 0.0% | 10000 | OK |
| `survey_year` | `int64` | `datetime` | 0.0% | 4 | OK |
| `quarter` | `str` | `categorical` | 0.0% | 4 | OK |
| `country` | `str` | `categorical` | 0.0% | 30 | OK |
| `region` | `str` | `categorical` | 0.0% | 6 | OK |
| `industry` | `str` | `categorical` | 0.0% | 9 | OK |
| `company_size` | `str` | `categorical` | 0.0% | 3 | OK |
| `num_employees` | `int64` | `numeric` | 0.0% | 2850 | OK |
| `annual_revenue_usd_millions` | `float64` | `numeric` | 0.0% | 8688 | OK |
| `company_founding_year` | `int64` | `datetime` | 0.0% | 33 | OK |
| `company_age` | `int64` | `numeric` | 0.0% | 36 | OK |
| `company_age_group` | `str` | `categorical` | 0.0% | 4 | OK |
| `ai_adoption_rate` | `float64` | `numeric` | 0.0% | 7829 | OK |
| `ai_adoption_stage` | `str` | `categorical` | 0.0% | 4 | OK |
| `years_using_ai` | `int64` | `numeric` | 0.0% | 11 | OK |
| `ai_primary_tool` | `str` | `categorical` | 0.0% | 6 | OK |
| `num_ai_tools_used` | `int64` | `numeric` | 0.0% | 6 | OK |
| `ai_use_case` | `str` | `categorical` | 0.0% | 8 | OK |
| `ai_projects_active` | `int64` | `numeric` | 0.0% | 21 | OK |
| `ai_training_hours` | `float64` | `numeric` | 0.0% | 6635 | OK |
| `ai_budget_percentage` | `float64` | `numeric` | 0.0% | 2258 | OK |
| `ai_maturity_score` | `float64` | `numeric` | 0.0% | 847 | OK |
| `ai_failure_rate` | `float64` | `numeric` | 0.0% | 3760 | OK |
| `ai_investment_per_employee` | `float64` | `numeric` | 0.0% | 148339 | OK |
| `regulatory_compliance_score` | `int64` | `numeric` | 0.0% | 61 | OK |
| `data_privacy_level` | `str` | `categorical` | 0.0% | 3 | OK |
| `ai_ethics_committee` | `str` | `categorical` | 0.0% | 2 | OK |
| `ai_risk_management_score` | `int64` | `numeric` | 0.0% | 56 | OK |
| `remote_work_percentage` | `float64` | `numeric` | 0.0% | 8115 | OK |
| `employee_satisfaction_score` | `float64` | `numeric` | 0.0% | 604 | OK |
| `task_automation_rate` | `float64` | `numeric` | 0.0% | 4831 | OK |
| `time_saved_per_week` | `float64` | `numeric` | 0.0% | 1655 | OK |
| `productivity_change_percent` | `float64` | `numeric` | 0.0% | 2816 | OK |
| `jobs_displaced` | `int64` | `numeric` | 0.0% | 1723 | OK |
| `jobs_created` | `int64` | `numeric` | 0.0% | 1651 | OK |
| `reskilled_employees` | `int64` | `numeric` | 0.0% | 2610 | OK |
| `revenue_growth_percent` | `float64` | `numeric` | 0.0% | 2742 | OK |
| `cost_reduction_percent` | `float64` | `numeric` | 0.0% | 1712 | OK |
| `innovation_score` | `int64` | `numeric` | 0.0% | 53 | OK |
| `customer_satisfaction` | `float64` | `numeric` | 0.0% | 773 | OK |
| `survey_source` | `str` | `categorical` | 0.0% | 4 | OK |
| `data_collection_method` | `str` | `categorical` | 0.0% | 4 | OK |

---

### Dataset: `dataset\stackoverflow\results.csv`
- **Source Directory:** `dataset//stackoverflow`
- **Records:** 49190 | **Columns:** 172 | **Missing Cells:** 4437449 (52.45%)
- **Granularity Classification:** **Mixed / Hierarchical (Individual within Organization)** (Contains both individual (aiagentimpactstrongly disagree, aiagentknowwrite, languagehaveworkedwith, aiagentimpactstrongly agree, aiagentchallengesstrongly agree, aiagentknowledge, aiagentchallengessomewhat disagree, languageswantentry, aiagentorchwrite, aiagentobswrite, aiagentimpactsomewhat agree, aiagentchange, aiagentchallengesstrongly disagree, aiagentchallengesneutral, aiagentextwrite, aiagentchallengessomewhat agree, agentusesgeneral, aiagentexternal, languagewanttoworkwith, aiagentimpactsomewhat disagree, aiagentobservesecure, languageadmired, aiagentimpactneutral, aiagentorchestration, languageshaveentry, languagechoice, aiagents, aiagent_uses, age) and organizational (techendorseintro, purchaseinfluence) fields.)

**Data-Quality Findings & Name-vs-Content Discrepancies:**
- High missingness in `AILearnHow` (42.56%).
- High missingness in `TechEndorse_13_TEXT` (95.92%).
- High missingness in `TechOppose_15_TEXT` (96.65%).
- High missingness in `JobSatPoints_1` (49.29%).
- High missingness in `JobSatPoints_2` (49.29%).
- High missingness in `JobSatPoints_3` (49.29%).
- High missingness in `JobSatPoints_4` (49.29%).
- High missingness in `JobSatPoints_5` (49.29%).
- High missingness in `JobSatPoints_6` (49.29%).
- High missingness in `JobSatPoints_7` (49.29%).
- High missingness in `JobSatPoints_8` (49.29%).
- High missingness in `JobSatPoints_9` (49.29%).
- High missingness in `JobSatPoints_10` (49.29%).
- High missingness in `JobSatPoints_11` (49.29%).
- High missingness in `JobSatPoints_13` (49.29%).
- High missingness in `JobSatPoints_14` (49.29%).
- High missingness in `JobSatPoints_15` (49.29%).
- High missingness in `JobSatPoints_16` (49.29%).
- High missingness in `JobSatPoints_15_TEXT` (98.65%).
- High missingness in `ToolCountWork` (43.87%).
- High missingness in `ToolCountPersonal` (48.0%).
- High missingness in `CompTotal` (49.45%).
- High missingness in `LanguageWantToWorkWith` (44.95%).
- High missingness in `LanguageAdmired` (52.29%).
- High missingness in `LanguagesHaveEntry` (91.9%).
- High missingness in `LanguagesWantEntry` (93.6%).
- High missingness in `DatabaseHaveWorkedWith` (48.06%).
- High missingness in `DatabaseWantToWorkWith` (59.88%).
- High missingness in `DatabaseAdmired` (64.84%).
- High missingness in `DatabaseHaveEntry` (95.63%).
- High missingness in `DatabaseWantEntry` (96.88%).
- High missingness in `PlatformHaveWorkedWith` (50.69%).
- High missingness in `PlatformWantToWorkWith` (60.53%).
- High missingness in `PlatformAdmired` (63.77%).
- High missingness in `PlatformHaveEntry` (91.96%).
- High missingness in `PlatformWantEntry` (93.7%).
- High missingness in `WebframeHaveWorkedWith` (53.26%).
- High missingness in `WebframeWantToWorkWith` (64.14%).
- High missingness in `WebframeAdmired` (68.06%).
- High missingness in `WebframeHaveEntry` (93.3%).
- High missingness in `WebframeWantEntry` (94.65%).
- High missingness in `DevEnvsHaveWorkedWith` (47.11%).
- High missingness in `DevEnvsWantToWorkWith` (58.09%).
- High missingness in `DevEnvsAdmired` (60.37%).
- High missingness in `DevEnvHaveEntry` (94.39%).
- High missingness in `DevEnvWantEntry` (95.71%).
- High missingness in `SOTagsHaveWorkedWith` (63.57%).
- High missingness in `SOTagsWantToWorkWith` (72.38%).
- High missingness in `SOTagsAdmired` (75.12%).
- High missingness in `SOTagsHaveEntry` (99.07%).
- High missingness in `SOTagsWant Entry` (99.13%).
- High missingness in `OpSysProfessional use` (41.28%).
- High missingness in `OfficeStackAsyncWantToWorkWith` (52.82%).
- High missingness in `OfficeStackAsyncAdmired` (54.85%).
- High missingness in `OfficeStackHaveEntry` (94.74%).
- High missingness in `OfficeStackWantEntry` (96.71%).
- High missingness in `CommPlatformWantToWorkWith` (52.53%).
- High missingness in `CommPlatformAdmired` (53.49%).
- High missingness in `CommPlatformHaveEntr` (97.0%).
- High missingness in `CommPlatformWantEntr` (97.59%).
- High missingness in `AIModelsHaveWorkedWith` (66.9%).
- High missingness in `AIModelsWantToWorkWith` (75.92%).
- High missingness in `AIModelsAdmired` (77.06%).
- High missingness in `AIModelsHaveEntry` (98.42%).
- High missingness in `AIModelsWantEntry` (99.03%).
- High missingness in `SO_Dev_Content` (53.58%).
- High missingness in `SO_Actions_1` (46.62%).
- High missingness in `SO_Actions_16` (50.52%).
- High missingness in `SO_Actions_3` (46.62%).
- High missingness in `SO_Actions_4` (46.62%).
- High missingness in `SO_Actions_5` (46.62%).
- High missingness in `SO_Actions_6` (46.62%).
- High missingness in `SO_Actions_9` (46.62%).
- High missingness in `SO_Actions_7` (46.62%).
- High missingness in `SO_Actions_10` (46.62%).
- High missingness in `SO_Actions_15` (46.62%).
- High missingness in `SO_Actions_15_TEXT` (98.33%).
- High missingness in `AIToolCurrently partially AI` (57.25%).
- High missingness in `AIToolDon't plan to use AI for this task` (48.4%).
- High missingness in `AIToolPlan to partially use AI` (54.15%).
- High missingness in `AIToolPlan to mostly use AI` (73.94%).
- High missingness in `AIToolCurrently mostly AI` (77.18%).
- High missingness in `AIExplain` (45.95%).
- High missingness in `AIAgent_Uses` (74.95%).
- High missingness in `AgentUsesGeneral` (88.2%).
- High missingness in `AIAgentImpactSomewhat agree` (79.37%).
- High missingness in `AIAgentImpactNeutral` (80.33%).
- High missingness in `AIAgentImpactSomewhat disagree` (88.23%).
- High missingness in `AIAgentImpactStrongly agree` (86.41%).
- High missingness in `AIAgentImpactStrongly disagree` (92.32%).
- High missingness in `AIAgentChallengesNeutral` (56.71%).
- High missingness in `AIAgentChallengesSomewhat disagree` (75.35%).
- High missingness in `AIAgentChallengesStrongly agree` (53.03%).
- High missingness in `AIAgentChallengesSomewhat agree` (55.38%).
- High missingness in `AIAgentChallengesStrongly disagree` (81.07%).
- High missingness in `AIAgentKnowledge` (93.09%).
- High missingness in `AIAgentKnowWrite` (98.44%).
- High missingness in `AIAgentOrchestration` (92.36%).
- High missingness in `AIAgentOrchWrite` (99.03%).
- High missingness in `AIAgentObserveSecure` (94.53%).
- High missingness in `AIAgentObsWrite` (99.46%).
- High missingness in `AIAgentExternal` (83.06%).
- High missingness in `AIAgentExtWrite` (98.25%).
- High missingness in `AIHuman` (40.65%).
- High missingness in `AIOpen` (54.18%).
- High missingness in `ConvertedCompYearly` (51.32%).
- High missingness in `JobSat` (45.78%).
- Name-Content Mismatch (Rule 7): `SODuration` name implies **Dimension_4_Performance_Metrics**, but actual content type is `categorical` (expected ['numeric']).

**Recommended Preprocessing Steps:**
- Evaluate imputation or missingness indicator for `AILearnHow` (42.56% null).
- Evaluate imputation or missingness indicator for `TechEndorse_13_TEXT` (95.92% null).
- Evaluate imputation or missingness indicator for `TechOppose_15_TEXT` (96.65% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_1` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_2` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_3` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_4` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_5` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_6` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_7` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_8` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_9` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_10` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_11` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_13` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_14` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_15` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_16` (49.29% null).
- Evaluate imputation or missingness indicator for `JobSatPoints_15_TEXT` (98.65% null).
- Evaluate imputation or missingness indicator for `ToolCountWork` (43.87% null).
- Evaluate imputation or missingness indicator for `ToolCountPersonal` (48.0% null).
- Evaluate imputation or missingness indicator for `CompTotal` (49.45% null).
- Evaluate imputation or missingness indicator for `LanguageWantToWorkWith` (44.95% null).
- Evaluate imputation or missingness indicator for `LanguageAdmired` (52.29% null).
- Evaluate imputation or missingness indicator for `LanguagesHaveEntry` (91.9% null).
- Evaluate imputation or missingness indicator for `LanguagesWantEntry` (93.6% null).
- Evaluate imputation or missingness indicator for `DatabaseHaveWorkedWith` (48.06% null).
- Evaluate imputation or missingness indicator for `DatabaseWantToWorkWith` (59.88% null).
- Evaluate imputation or missingness indicator for `DatabaseAdmired` (64.84% null).
- Evaluate imputation or missingness indicator for `DatabaseHaveEntry` (95.63% null).
- Evaluate imputation or missingness indicator for `DatabaseWantEntry` (96.88% null).
- Evaluate imputation or missingness indicator for `PlatformHaveWorkedWith` (50.69% null).
- Evaluate imputation or missingness indicator for `PlatformWantToWorkWith` (60.53% null).
- Evaluate imputation or missingness indicator for `PlatformAdmired` (63.77% null).
- Evaluate imputation or missingness indicator for `PlatformHaveEntry` (91.96% null).
- Evaluate imputation or missingness indicator for `PlatformWantEntry` (93.7% null).
- Evaluate imputation or missingness indicator for `WebframeHaveWorkedWith` (53.26% null).
- Evaluate imputation or missingness indicator for `WebframeWantToWorkWith` (64.14% null).
- Evaluate imputation or missingness indicator for `WebframeAdmired` (68.06% null).
- Evaluate imputation or missingness indicator for `WebframeHaveEntry` (93.3% null).
- Evaluate imputation or missingness indicator for `WebframeWantEntry` (94.65% null).
- Evaluate imputation or missingness indicator for `DevEnvsHaveWorkedWith` (47.11% null).
- Evaluate imputation or missingness indicator for `DevEnvsWantToWorkWith` (58.09% null).
- Evaluate imputation or missingness indicator for `DevEnvsAdmired` (60.37% null).
- Evaluate imputation or missingness indicator for `DevEnvHaveEntry` (94.39% null).
- Evaluate imputation or missingness indicator for `DevEnvWantEntry` (95.71% null).
- Evaluate imputation or missingness indicator for `SOTagsHaveWorkedWith` (63.57% null).
- Evaluate imputation or missingness indicator for `SOTagsWantToWorkWith` (72.38% null).
- Evaluate imputation or missingness indicator for `SOTagsAdmired` (75.12% null).
- Evaluate imputation or missingness indicator for `SOTagsHaveEntry` (99.07% null).
- Evaluate imputation or missingness indicator for `SOTagsWant Entry` (99.13% null).
- Evaluate imputation or missingness indicator for `OpSysProfessional use` (41.28% null).
- Evaluate imputation or missingness indicator for `OfficeStackAsyncWantToWorkWith` (52.82% null).
- Evaluate imputation or missingness indicator for `OfficeStackAsyncAdmired` (54.85% null).
- Evaluate imputation or missingness indicator for `OfficeStackHaveEntry` (94.74% null).
- Evaluate imputation or missingness indicator for `OfficeStackWantEntry` (96.71% null).
- Evaluate imputation or missingness indicator for `CommPlatformWantToWorkWith` (52.53% null).
- Evaluate imputation or missingness indicator for `CommPlatformAdmired` (53.49% null).
- Evaluate imputation or missingness indicator for `CommPlatformHaveEntr` (97.0% null).
- Evaluate imputation or missingness indicator for `CommPlatformWantEntr` (97.59% null).
- Evaluate imputation or missingness indicator for `AIModelsHaveWorkedWith` (66.9% null).
- Evaluate imputation or missingness indicator for `AIModelsWantToWorkWith` (75.92% null).
- Evaluate imputation or missingness indicator for `AIModelsAdmired` (77.06% null).
- Evaluate imputation or missingness indicator for `AIModelsHaveEntry` (98.42% null).
- Evaluate imputation or missingness indicator for `AIModelsWantEntry` (99.03% null).
- Evaluate imputation or missingness indicator for `SO_Dev_Content` (53.58% null).
- Evaluate imputation or missingness indicator for `SO_Actions_1` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_16` (50.52% null).
- Evaluate imputation or missingness indicator for `SO_Actions_3` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_4` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_5` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_6` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_9` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_7` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_10` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_15` (46.62% null).
- Evaluate imputation or missingness indicator for `SO_Actions_15_TEXT` (98.33% null).
- Evaluate imputation or missingness indicator for `AIToolCurrently partially AI` (57.25% null).
- Evaluate imputation or missingness indicator for `AIToolDon't plan to use AI for this task` (48.4% null).
- Evaluate imputation or missingness indicator for `AIToolPlan to partially use AI` (54.15% null).
- Evaluate imputation or missingness indicator for `AIToolPlan to mostly use AI` (73.94% null).
- Evaluate imputation or missingness indicator for `AIToolCurrently mostly AI` (77.18% null).
- Evaluate imputation or missingness indicator for `AIExplain` (45.95% null).
- Evaluate imputation or missingness indicator for `AIAgent_Uses` (74.95% null).
- Evaluate imputation or missingness indicator for `AgentUsesGeneral` (88.2% null).
- Evaluate imputation or missingness indicator for `AIAgentImpactSomewhat agree` (79.37% null).
- Evaluate imputation or missingness indicator for `AIAgentImpactNeutral` (80.33% null).
- Evaluate imputation or missingness indicator for `AIAgentImpactSomewhat disagree` (88.23% null).
- Evaluate imputation or missingness indicator for `AIAgentImpactStrongly agree` (86.41% null).
- Evaluate imputation or missingness indicator for `AIAgentImpactStrongly disagree` (92.32% null).
- Evaluate imputation or missingness indicator for `AIAgentChallengesNeutral` (56.71% null).
- Evaluate imputation or missingness indicator for `AIAgentChallengesSomewhat disagree` (75.35% null).
- Evaluate imputation or missingness indicator for `AIAgentChallengesStrongly agree` (53.03% null).
- Evaluate imputation or missingness indicator for `AIAgentChallengesSomewhat agree` (55.38% null).
- Evaluate imputation or missingness indicator for `AIAgentChallengesStrongly disagree` (81.07% null).
- Evaluate imputation or missingness indicator for `AIAgentKnowledge` (93.09% null).
- Evaluate imputation or missingness indicator for `AIAgentKnowWrite` (98.44% null).
- Evaluate imputation or missingness indicator for `AIAgentOrchestration` (92.36% null).
- Evaluate imputation or missingness indicator for `AIAgentOrchWrite` (99.03% null).
- Evaluate imputation or missingness indicator for `AIAgentObserveSecure` (94.53% null).
- Evaluate imputation or missingness indicator for `AIAgentObsWrite` (99.46% null).
- Evaluate imputation or missingness indicator for `AIAgentExternal` (83.06% null).
- Evaluate imputation or missingness indicator for `AIAgentExtWrite` (98.25% null).
- Evaluate imputation or missingness indicator for `AIHuman` (40.65% null).
- Evaluate imputation or missingness indicator for `AIOpen` (54.18% null).
- Evaluate imputation or missingness indicator for `ConvertedCompYearly` (51.32% null).
- Evaluate imputation or missingness indicator for `JobSat` (45.78% null).

**Column Schema & Empirical Verification:**

| Column Name | Pandas Dtype | Verified Semantic Type | Missing % | Unique Values | Verification Flags |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `﻿"ResponseId"` | `int64` | `numeric` | 0.0% | 49190 | OK |
| `MainBranch` | `str` | `categorical` | 0.0% | 6 | OK |
| `Age` | `str` | `categorical` | 0.0% | 7 | OK |
| `EdLevel` | `str` | `categorical` | 2.12% | 8 | OK |
| `Employment` | `str` | `categorical` | 1.73% | 6 | OK |
| `EmploymentAddl` | `str` | `categorical` | 8.77% | 171 | OK |
| `WorkExp` | `float64` | `numeric` | 12.8% | 72 | OK |
| `LearnCodeChoose` | `str` | `categorical` | 4.74% | 3 | OK |
| `LearnCode` | `str` | `categorical` | 31.78% | 2767 | OK |
| `LearnCodeAI` | `str` | `categorical` | 8.11% | 5 | OK |
| `AILearnHow` | `str` | `categorical` | 42.56% | 1677 | OK |
| `YearsCode` | `float64` | `numeric` | 12.5% | 78 | OK |
| `DevType` | `str` | `categorical` | 11.2% | 32 | OK |
| `OrgSize` | `str` | `categorical` | 30.52% | 9 | OK |
| `ICorPM` | `str` | `categorical` | 32.42% | 2 | OK |
| `RemoteWork` | `str` | `categorical` | 31.33% | 5 | OK |
| `PurchaseInfluence` | `str` | `categorical` | 23.89% | 5 | OK |
| `TechEndorseIntro` | `str` | `categorical` | 23.65% | 3 | OK |
| `TechEndorse_1` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_2` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_3` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_4` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_5` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_6` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_7` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_8` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_9` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_13` | `float64` | `numeric` | 26.87% | 14 | OK |
| `TechEndorse_13_TEXT` | `str` | `string` | 95.92% | 1575 | OK |
| `TechOppose_1` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_2` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_3` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_5` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_7` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_9` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_11` | `float64` | `numeric` | 30.36% | 14 | OK |
| `TechOppose_13` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_16` | `float64` | `numeric` | 30.36% | 15 | OK |
| `TechOppose_15` | `float64` | `numeric` | 30.36% | 16 | OK |
| `TechOppose_15_TEXT` | `str` | `string` | 96.65% | 1211 | OK |
| `Industry` | `str` | `categorical` | 31.61% | 15 | OK |
| `JobSatPoints_1` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_2` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_3` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_4` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_5` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_6` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_7` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_8` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_9` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_10` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_11` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_13` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_14` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_15` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_16` | `float64` | `numeric` | 49.29% | 15 | OK |
| `JobSatPoints_15_TEXT` | `str` | `string` | 98.65% | 571 | OK |
| `AIThreat` | `str` | `categorical` | 26.66% | 3 | OK |
| `NewRole` | `str` | `categorical` | 27.78% | 5 | OK |
| `ToolCountWork` | `float64` | `numeric` | 43.87% | 114 | OK |
| `ToolCountPersonal` | `float64` | `numeric` | 48.0% | 87 | OK |
| `Country` | `str` | `categorical` | 27.96% | 177 | OK |
| `Currency` | `str` | `categorical` | 27.96% | 142 | OK |
| `CompTotal` | `float64` | `numeric` | 49.45% | 2678 | OK |
| `LanguageChoice` | `str` | `categorical` | 34.51% | 2 | OK |
| `LanguageHaveWorkedWith` | `str` | `string` | 35.62% | 15477 | OK |
| `LanguageWantToWorkWith` | `str` | `string` | 44.95% | 13740 | OK |
| `LanguageAdmired` | `str` | `string` | 52.29% | 8088 | OK |
| `LanguagesHaveEntry` | `str` | `string` | 91.9% | 1896 | OK |
| `LanguagesWantEntry` | `str` | `string` | 93.6% | 1413 | OK |
| `DatabaseChoice` | `str` | `categorical` | 35.58% | 2 | OK |
| `DatabaseHaveWorkedWith` | `str` | `string` | 48.06% | 6669 | OK |
| `DatabaseWantToWorkWith` | `str` | `string` | 59.88% | 5478 | OK |
| `DatabaseAdmired` | `str` | `categorical` | 64.84% | 2756 | OK |
| `DatabaseHaveEntry` | `str` | `string` | 95.63% | 1128 | OK |
| `DatabaseWantEntry` | `str` | `string` | 96.88% | 837 | OK |
| `PlatformChoice` | `str` | `categorical` | 36.45% | 2 | OK |
| `PlatformHaveWorkedWith` | `str` | `string` | 50.69% | 18801 | OK |
| `PlatformWantToWorkWith` | `str` | `string` | 60.53% | 13343 | OK |
| `PlatformAdmired` | `str` | `string` | 63.77% | 11035 | OK |
| `PlatformHaveEntry` | `str` | `string` | 91.96% | 1838 | OK |
| `PlatformWantEntry` | `str` | `string` | 93.7% | 1391 | OK |
| `WebframeChoice` | `str` | `categorical` | 36.59% | 2 | OK |
| `WebframeHaveWorkedWith` | `str` | `string` | 53.26% | 7417 | OK |
| `WebframeWantToWorkWith` | `str` | `string` | 64.14% | 5727 | OK |
| `WebframeAdmired` | `str` | `string` | 68.06% | 3173 | OK |
| `WebframeHaveEntry` | `str` | `string` | 93.3% | 1676 | OK |
| `WebframeWantEntry` | `str` | `string` | 94.65% | 1370 | OK |
| `DevEnvsChoice` | `str` | `categorical` | 36.82% | 2 | OK |
| `DevEnvsHaveWorkedWith` | `str` | `string` | 47.11% | 7765 | OK |
| `DevEnvsWantToWorkWith` | `str` | `string` | 58.09% | 5413 | OK |
| `DevEnvsAdmired` | `str` | `string` | 60.37% | 3941 | OK |
| `DevEnvHaveEntry` | `str` | `string` | 94.39% | 983 | OK |
| `DevEnvWantEntry` | `str` | `string` | 95.71% | 738 | OK |
| `SOTagsHaveWorkedWith` | `str` | `categorical` | 63.57% | 1798 | OK |
| `SOTagsWantToWorkWith` | `str` | `categorical` | 72.38% | 2159 | OK |
| `SOTagsAdmired` | `str` | `categorical` | 75.12% | 1138 | OK |
| `SOTagsHaveEntry` | `str` | `string` | 99.07% | 347 | OK |
| `SOTagsWant Entry` | `str` | `string` | 99.13% | 323 | OK |
| `OpSysPersonal use` | `str` | `categorical` | 36.13% | 1903 | OK |
| `OpSysProfessional use` | `str` | `categorical` | 41.28% | 1371 | OK |
| `OfficeStackAsyncHaveWorkedWith` | `str` | `string` | 39.3% | 6684 | OK |
| `OfficeStackAsyncWantToWorkWith` | `str` | `categorical` | 52.82% | 3927 | OK |
| `OfficeStackAsyncAdmired` | `str` | `categorical` | 54.85% | 2964 | OK |
| `OfficeStackHaveEntry` | `str` | `string` | 94.74% | 1197 | OK |
| `OfficeStackWantEntry` | `str` | `string` | 96.71% | 809 | OK |
| `CommPlatformHaveWorkedWith` | `str` | `string` | 38.88% | 6108 | OK |
| `CommPlatformWantToWorkWith` | `str` | `string` | 52.53% | 4781 | OK |
| `CommPlatformAdmired` | `str` | `categorical` | 53.49% | 4223 | OK |
| `CommPlatformHaveEntr` | `str` | `string` | 97.0% | 675 | OK |
| `CommPlatformWantEntr` | `str` | `string` | 97.59% | 582 | OK |
| `AIModelsChoice` | `str` | `categorical` | 38.53% | 2 | OK |
| `AIModelsHaveWorkedWith` | `str` | `categorical` | 66.9% | 2284 | OK |
| `AIModelsWantToWorkWith` | `str` | `categorical` | 75.92% | 1940 | OK |
| `AIModelsAdmired` | `str` | `categorical` | 77.06% | 1433 | OK |
| `AIModelsHaveEntry` | `str` | `string` | 98.42% | 459 | OK |
| `AIModelsWantEntry` | `str` | `string` | 99.03% | 299 | OK |
| `SOAccount` | `str` | `categorical` | 33.33% | 3 | OK |
| `SOVisitFreq` | `str` | `categorical` | 33.5% | 7 | OK |
| `SODuration` | `str` | `categorical` | 33.67% | 7 | OK |
| `SOPartFreq` | `str` | `categorical` | 34.48% | 8 | OK |
| `SO_Dev_Content` | `str` | `categorical` | 53.58% | 1756 | OK |
| `SO_Actions_1` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_16` | `float64` | `numeric` | 50.52% | 10 | OK |
| `SO_Actions_3` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_4` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_5` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_6` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_9` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_7` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_10` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_15` | `float64` | `numeric` | 46.62% | 15 | OK |
| `SO_Actions_15_TEXT` | `str` | `string` | 98.33% | 763 | OK |
| `SOComm` | `str` | `categorical` | 35.55% | 6 | OK |
| `SOFriction` | `str` | `categorical` | 37.41% | 5 | OK |
| `AISelect` | `str` | `categorical` | 31.45% | 5 | OK |
| `AISent` | `str` | `categorical` | 31.97% | 6 | OK |
| `AIAcc` | `str` | `categorical` | 32.31% | 5 | OK |
| `AIComplex` | `str` | `categorical` | 32.34% | 6 | OK |
| `AIToolCurrently partially AI` | `str` | `categorical` | 57.25% | 3746 | OK |
| `AIToolDon't plan to use AI for this task` | `str` | `categorical` | 48.4% | 3558 | OK |
| `AIToolPlan to partially use AI` | `str` | `categorical` | 54.15% | 4460 | OK |
| `AIToolPlan to mostly use AI` | `str` | `categorical` | 73.94% | 2214 | OK |
| `AIToolCurrently mostly AI` | `str` | `categorical` | 77.18% | 1747 | OK |
| `AIFrustration` | `str` | `categorical` | 35.92% | 100 | OK |
| `AIExplain` | `str` | `string` | 45.95% | 11230 | OK |
| `AIAgents` | `str` | `categorical` | 35.11% | 6 | OK |
| `AIAgentChange` | `str` | `categorical` | 35.6% | 5 | OK |
| `AIAgent_Uses` | `str` | `categorical` | 74.95% | 397 | OK |
| `AgentUsesGeneral` | `str` | `categorical` | 88.2% | 152 | OK |
| `AIAgentImpactSomewhat agree` | `str` | `categorical` | 79.37% | 222 | OK |
| `AIAgentImpactNeutral` | `str` | `categorical` | 80.33% | 232 | OK |
| `AIAgentImpactSomewhat disagree` | `str` | `categorical` | 88.23% | 161 | OK |
| `AIAgentImpactStrongly agree` | `str` | `categorical` | 86.41% | 200 | OK |
| `AIAgentImpactStrongly disagree` | `str` | `categorical` | 92.32% | 159 | OK |
| `AIAgentChallengesNeutral` | `str` | `categorical` | 56.71% | 126 | OK |
| `AIAgentChallengesSomewhat disagree` | `str` | `categorical` | 75.35% | 89 | OK |
| `AIAgentChallengesStrongly agree` | `str` | `categorical` | 53.03% | 123 | OK |
| `AIAgentChallengesSomewhat agree` | `str` | `categorical` | 55.38% | 124 | OK |
| `AIAgentChallengesStrongly disagree` | `str` | `categorical` | 81.07% | 83 | OK |
| `AIAgentKnowledge` | `str` | `categorical` | 93.09% | 528 | OK |
| `AIAgentKnowWrite` | `str` | `string` | 98.44% | 561 | OK |
| `AIAgentOrchestration` | `str` | `categorical` | 92.36% | 620 | OK |
| `AIAgentOrchWrite` | `str` | `string` | 99.03% | 332 | OK |
| `AIAgentObserveSecure` | `str` | `categorical` | 94.53% | 314 | OK |
| `AIAgentObsWrite` | `str` | `string` | 99.46% | 195 | OK |
| `AIAgentExternal` | `str` | `categorical` | 83.06% | 1311 | OK |
| `AIAgentExtWrite` | `str` | `string` | 98.25% | 421 | OK |
| `AIHuman` | `str` | `categorical` | 40.65% | 574 | OK |
| `AIOpen` | `str` | `string` | 54.18% | 20137 | OK |
| `ConvertedCompYearly` | `float64` | `numeric` | 51.32% | 6237 | OK |
| `JobSat` | `float64` | `numeric` | 45.78% | 11 | OK |

---

### Dataset: `dataset\stackoverflow\schema.csv`
- **Source Directory:** `dataset//stackoverflow`
- **Records:** 139 | **Columns:** 6 | **Missing Cells:** 180 (21.58%)
- **Granularity Classification:** **Unclassified / Aggregated / System-Level** (No explicit individual or organizational identifiers verified.)

**Data-Quality Findings & Name-vs-Content Discrepancies:**
- High missingness in `sub` (64.75%).
- High missingness in `sq_id` (64.75%).

**Recommended Preprocessing Steps:**
- Evaluate imputation or missingness indicator for `sub` (64.75% null).
- Evaluate imputation or missingness indicator for `sq_id` (64.75% null).

**Column Schema & Empirical Verification:**

| Column Name | Pandas Dtype | Verified Semantic Type | Missing % | Unique Values | Verification Flags |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `﻿"qid"` | `str` | `string` | 0.0% | 94 | OK |
| `qname` | `str` | `id` | 0.0% | 139 | OK |
| `question` | `str` | `string` | 0.0% | 93 | OK |
| `type` | `str` | `categorical` | 0.0% | 4 | OK |
| `sub` | `str` | `id` | 64.75% | 45 | OK |
| `sq_id` | `float64` | `numeric` | 64.75% | 15 | OK |

---
