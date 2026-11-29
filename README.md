# GenAI Adoption and Maturity Framework (GAMF)

**Research Title:** *Development and Validation of a Generative AI Adoption and Maturity Framework for Software Service Organizations: An Empirical Investigation of Project Delivery Effectiveness and Organizational Performance*

---

## 1. Project Overview

This repository implements the complete 10-phase empirical and machine learning pipeline for the **GenAI Adoption and Maturity Framework (GAMF)** across a modular Python package (`src/gamf/`), 10 sequential Jupyter notebooks (`notebooks/`), an interactive Streamlit web application (`app/streamlit_app.py`), and a `pytest` unit test suite (`tests/`).

### Seven Maturity Dimensions (30 Likert Indicators: `Q07`–`Q36`)
| Code | Dimension | Indicators |
| :--- | :--- | :--- |
| **D1** | Strategy and Leadership | `Q07`–`Q10` |
| **D2** | Tooling and Integration | `Q11`–`Q14` |
| **D3** | Data and Knowledge Readiness | `Q15`–`Q18` |
| **D4** | Skills and Culture | `Q19`–`Q22` |
| **D5** | GenAI Across the Software Development Lifecycle | `Q23`–`Q27` |
| **D6** | Governance and Responsible AI | `Q28`–`Q32` |
| **D7** | Measurement of Value | `Q33`–`Q36` |

### Implemented Algorithms & Mathematical Formulations

#### 1. Algorithm 1 — Hybrid GenAI Maturity Index (`src/gamf/models/maturity_index.py`)
Each organization's dimension score $D_{ij} \in [1, 5]$ ($j \in \{\text{D1},\dots,\text{D7}\}$) is the arithmetic mean of its valid 5-point Likert indicators (excluding `"Not sure / Not applicable"`). Dimension weights combine expert judgment and data dispersion:

- **Fuzzy Analytic Hierarchy Process (Fuzzy AHP):**
  Crisp pairwise ratios $a_{ij}$ are converted to Triangular Fuzzy Numbers $\tilde{a}_{ij} = (l_{ij}, m_{ij}, u_{ij})$ and verified via Saaty's Consistency Ratio ($RI_7 = 1.32$):
  $$CI = \frac{\lambda_{\max} - n}{n - 1}, \qquad CR = \frac{CI}{RI_n} < 0.10$$
  Buckley's fuzzy geometric mean yields $\tilde{r}_i = \left(\prod_{j=1}^{n} \tilde{a}_{ij}\right)^{1/n}$ and fuzzy weights $\tilde{w}_i = \tilde{r}_i \otimes \left(\sum_{k=1}^{n} \tilde{r}_k\right)^{-1}$, defuzzified via Center-of-Area $w_i^{\text{AHP}} = \frac{l_i + m_i + u_i}{3}$ and normalized to sum to 1.
- **Shannon Entropy Weight Method (EWM):**
  Columns are min-max normalized to $z_{ij} \in [0, 1]$ and column-normalized to $p_{ij} = \frac{z_{ij}}{\sum_i z_{ij}}$:
  $$e_j = -\frac{1}{\ln n} \sum_{i=1}^{n} p_{ij} \ln p_{ij}, \qquad d_j = 1 - e_j, \qquad w_j^{\text{EWM}} = \frac{d_j}{\sum_{k=1}^{7} d_k}$$
- **Hybrid Weight Synthesis & Index:**
  $$w_j^{\text{mult}} = \frac{w_j^{\text{AHP}} \cdot w_j^{\text{EWM}}}{\sum_{k=1}^{7} w_k^{\text{AHP}} \cdot w_k^{\text{EWM}}}, \qquad w_j^{\text{conv}}(\alpha) = \alpha w_j^{\text{AHP}} + (1 - \alpha) w_j^{\text{EWM}} \quad (\alpha \in [0, 1])$$
  $$M_i = \sum_{j=1}^{7} w_j D_{ij} \in [1, 5], \qquad M_i^{(100)} = \frac{M_i - 1}{4} \times 100 \in [0, 100]$$

| Dimension | Fuzzy AHP ($w^{\text{AHP}}$) | Entropy EWM ($w^{\text{EWM}}$) | Hybrid Multiplicative ($w^{\text{mult}}$) | Hybrid Convex ($\alpha = 0.5$) |
| :--- | :---: | :---: | :---: | :---: |
| **D1** Strategy and Leadership | `0.1698` | `0.1309` | `0.1582` | `0.1504` |
| **D2** Tooling and Integration | `0.1509` | `0.1147` | `0.1232` | `0.1328` |
| **D3** Data and Knowledge Readiness | `0.1286` | `0.1560` | `0.1428` | `0.1423` |
| **D4** Skills and Culture | `0.1202` | `0.1292` | `0.1106` | `0.1247` |
| **D5** GenAI Across the SDLC | `0.1815` | `0.1213` | `0.1567` | `0.1514` |
| **D6** Governance and Responsible AI | `0.1412` | `0.1742` | `0.1751` | `0.1577` |
| **D7** Measurement of Value | `0.1078` | `0.1735` | `0.1332` | `0.1407` |

#### 2. Algorithm 2 — Learned Maturity Levels (`src/gamf/models/clustering.py`)
Standardized 7-D profiles $z_i \in \mathbb{R}^7$ are modeled as a $K=5$ Gaussian Mixture Model (evaluated across `full`, `tied`, and `diag` covariances by BIC, and benchmarked against K-Means and Latent Profile Analysis):
$$p(z_i) = \sum_{k=1}^{5} \pi_k \, \mathcal{N}(z_i \mid \mu_k, \Sigma_k), \qquad R^2_{\text{ent}} = 1 - \frac{-\sum_{i=1}^{n}\sum_{k=1}^{5} \hat{\gamma}_{ik} \ln \hat{\gamma}_{ik}}{n \ln 5}$$
Unordered clusters $c$ are sorted monotonically by ascending cluster mean maturity $\bar{M}_c$ and mapped to **Level 1: Exploring** through **Level 5: Transformative**.

#### 3. Algorithm 3 — MPI-Net Predictive Ensemble & SHAP (`src/gamf/models/mpi_net.py`)
Two-stage stacked regressor trained with 5-fold `GroupKFold` grouped by `firm_id` to prevent cross-respondent leakage, combining three tree base learners (`XGBRegressor`, `LGBMRegressor`, `RandomForestRegressor`) with a `RidgeCV` meta-learner:
$$\hat{y}(x) = \beta_0 + \sum_{m=1}^{3} \beta_m \hat{f}_m(x)$$
Local explanations use exact meta-weighted TreeSHAP attributions across the three base models:
$$\phi_j(x) = \sum_{m=1}^{3} \beta_m \phi_j^{(m)}(x), \qquad \phi_0 = \beta_0 + \sum_{m=1}^{3} \beta_m \phi_0^{(m)}$$

#### 4. Algorithm 4 — GenAI Staggered Difference-in-Differences (`src/gamf/models/did.py`)
Callaway & Sant'Anna (2021) group-time average treatment effect on the treated ($G_i = g$ treated cohort, $G_i = 0$ never-treated control, baseline period $g - 1$):
$$ATT(g, t) = \mathbb{E}\!\left[Y_{i,t} - Y_{i,g-1} \mid G_i = g\right] - \mathbb{E}\!\left[Y_{i,t} - Y_{i,g-1} \mid G_i = 0\right]$$
Cohort-size weighted dynamic event-study estimates $\theta(e)$ ($e = t - g$) are evaluated with 95% confidence intervals $\hat{\theta} \pm 1.96 \cdot SE$ and a joint Wald test for parallel pre-trends ($H_0: \theta(e) = 0 \;\forall\, e < -1$).

#### 5. Psychometrics, PLS-SEM & fsQCA (`src/gamf/models/sem_fsqca.py`)
- **Measurement Reliability & Validity:**
  $$\alpha = \frac{k}{k - 1}\left(1 - \frac{\sum_{q=1}^{k} s_q^2}{s_T^2}\right), \qquad \rho_c = \frac{\left(\sum_{q=1}^{k} \lambda_q\right)^2}{\left(\sum_{q=1}^{k} \lambda_q\right)^2 + \sum_{q=1}^{k} (1 - \lambda_q^2)}, \qquad AVE = \frac{1}{k}\sum_{q=1}^{k} \lambda_q^2$$
  Verified alongside Fornell-Larcker ($\sqrt{AVE_c} > \max_{c' \neq c} |r_{cc'}|$), Heterotrait-Monotrait (HTMT) ratios, and Harman's single-factor common-method bias check.
- **Structural Mediation & Moderation (5,000-sample bootstrap + 7-fold Stone-Geisser $Q^2$):**
  $$\text{DELIV} = a \cdot \text{Maturity} + \gamma \cdot D6 + \delta \cdot (\text{Maturity} \times D6) + \varepsilon_1$$
  $$\text{PERF} = c' \cdot \text{Maturity} + b \cdot \text{DELIV} + \varepsilon_2, \qquad VAF = \frac{a \cdot b}{c' + a \cdot b}$$
- **fsQCA:** Direct logistic fuzzy-set calibration into $[0, 1]$ around empirical 5th/50th/95th percentile anchors, sufficiency consistency $\frac{\sum \min(X_i, Y_i)}{\sum X_i}$ and coverage $\frac{\sum \min(X_i, Y_i)}{\sum Y_i}$, followed by Quine-McCluskey truth-table minimization.

#### 6. Algorithm 5 — Counterfactual Recommendation Engine (`src/gamf/models/recommender.py`)
Simulates feasible single-dimension ($\Delta_j \in \{0.5, 1.0, 1.5\}$) and paired two-dimension upgrades ($\Delta_{j_1} + \Delta_{j_2}$) subject to an effort budget $B$ and Likert ceiling:
$$\max_{\Delta \ge 0} \; \widehat{\text{PERF}}(D + \Delta) - \widehat{\text{PERF}}(D) \quad \text{s.t.} \quad \sum_{j=1}^{7} \Delta_j \le B, \;\; D_j + \Delta_j \le 5.0$$
Candidates are ranked by predicted performance gain $\Delta \widehat{\text{PERF}}$ and return per unit effort $\text{ROI} = \frac{\Delta \widehat{\text{PERF}}}{\sum_j \Delta_j}$, reporting maturity level transitions and $\Delta \widehat{\text{DELIV}}$.

---

## 2. Repository Structure

```text
GAMF-master/
├── analysis_plan.md                # Frozen pre-registered analysis plan + dated amendments (git-tracked)
├── README.md
├── pyproject.toml                  # Project metadata, dependencies, pytest config
├── config/                         # Harmonisation mapping (SO 2023-2025)
├── data/                           # Not distributed (see Section 7)
│   ├── external/                   # Official Stack Overflow releases, as downloaded
│   │   ├── stackoverflow_2023/     #   survey_results_public.csv, schema, README, survey PDF
│   │   ├── stackoverflow_2024/
│   │   └── stackoverflow_2025/
│   ├── raw/                        # Read-only working copies used by the scripts
│   ├── processed/                  # Analysis-ready Parquet files (generated)
│   └── schemas/                    # JSON schema contracts & dataset registry
├── instruments/
│   ├── gamf_questionnaire/         # GAMF organizational questionnaire (Q01-Q54) and codebook
│   └── expert_panel/               # Expert-panel form (.xlsx) and readable questionnaire (.md)
├── src/                            # Numbered analysis scripts (01-21) and the gamf package
├── outputs/
│   ├── results/                    # Result tables (.csv), test logs (.json), provenance checks
│   ├── tables/                     # Formatted Chapter 4 tables (.md)
│   ├── figures/                    # Chapter 4 figures (.png 300 dpi, .pdf vector)
│   └── results_report.md           # Results, deviations and limitations
├── docs/
│   ├── data_provenance.md          # Data sources, pre-registration timing, licence (Section 4.1)
│   └── dataset_inventory_original_repo.md
├── deliverables/
│   └── chapter4_package/ (+ .zip)  # Plan, results, tables, figures and provenance for chapter writing
├── scripts/audit_datasets.py       # Read-only dataset audit utility
├── notebooks/                      # Original Phase 1-10 notebooks (run on SYNTHETIC data)
├── app/streamlit_app.py            # Original dashboard (SYNTHETIC data)
└── tests/                          # pytest suite
    └── outputs_SYNTHETIC/          # Software-test outputs on synthetic data - not results
```

---

## 3. Prerequisites & Environment Setup

The project includes a pre-configured virtual environment (`.venv`). Make sure Python >= 3.12 and `uv` (or `pip`) are available.

### Option A: Using the existing `.venv`
```powershell
# Verify Python & package imports
.venv\Scripts\python.exe -c "import gamf, numpy, pandas, sklearn, xgboost, lightgbm, shap, statsmodels, streamlit, pytest; print('Environment ready')"
```

If `gamf` is not yet registered on `PYTHONPATH` in a fresh virtual environment, either install editable or add `src` via `.pth`:
```powershell
uv sync --extra dev
# Or offline if dependencies are already installed:
Set-Content -Path .venv\Lib\site-packages\gamf.pth -Value (Resolve-Path src).Path
```

---

## 4. How to Run the Project

### Step 1: Execute the 10 Phase Notebooks Sequentially
The notebooks in `notebooks/` are designed to run in order (`Phase_01` $\to$ `Phase_10`) because downstream phases consume processed datasets and trained models exported by earlier phases.

Run them interactively in **VS Code / JupyterLab**, or execute them headlessly from PowerShell:

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_01_Project_Setup_Research_Specification_and_Data_Schema.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_02_Seven_Dimensions_Indicators_and_Synthetic_Dataset.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_03_Fuzzy_AHP_Entropy_and_Hybrid_Maturity_Index.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_04_GMM_Maturity_Classification.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_05_Predictive_Ensemble_and_SHAP.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_06_GenAI_Difference-in-Differences.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_07_PLS-SEM_and_fsQCA.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_08_Counterfactual_Recommendation_Engine.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_09_Streamlit_Dashboard.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\Phase_10_Testing_Validation_and_Documentation.ipynb
```

Or run all 10 in a single PowerShell loop:
```powershell
Get-ChildItem notebooks\Phase_*.ipynb | Sort-Object Name | ForEach-Object {
    Write-Host "Executing $($_.Name)..."
    .venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "Failed on $($_.Name)" }
}
```

### Step 2: Run the Unit Test Suite (`pytest`)
Run all mathematical, statistical, and pipeline tests from the repository root:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### Step 3: Launch the Interactive Streamlit Dashboard
After Phases 1–8 have exported artifacts to `models/`, `data/processed/`, and `tests/outputs_SYNTHETIC/legacy_reports/metrics/`, start the web dashboard:
```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).

Dashboard tabs include:
- **Maturity Assessment:** Input via 7-dimension sliders or the 30-indicator Likert questionnaire (`"Not sure / Not applicable"` supported), radar benchmark chart, and GMM Level 1–5 posterior probabilities.
- **MPI-Net & SHAP:** Predicted Delivery Effectiveness & Organizational Performance with local SHAP dimension drivers and 5-fold firm-grouped CV metrics.
- **Counterfactual Roadmap:** Effort-budgeted simulation of dimension improvements ranked by expected gain and ROI.
- **Empirical Research & Datasets:** Staggered DiD estimates, PLS-SEM paths, fsQCA causal recipes, and `docs/dataset_inventory_original_repo.md`.

---

## 5. Dataset Provenance & Token-Efficiency Rules

- Raw files in `data/external/` are **never modified**; all cleaned and aggregated outputs are written to `data/processed/`.
- Large CSVs (`ai_company_adoption.csv`, `stackoverflow/results.csv`) are streamed in chunks (`chunksize`) rather than loaded monolithically.
- **Synthetic Survey Data (`Phase 2`):** Because empirical primary survey responses are not yet collected, `Phase 2` generates a reproducible synthetic dataset (`150` fictional firms, `600` responses, `RANDOM_SEED=42`) strictly for pipeline verification.
- **Repository Panel (`Phase 6`):** Loaders for GH Archive, AIDev, DevGPT, and Public Jira reside in `src/gamf/data/repo_panels.py`. When raw external repository dumps are absent under `data/external/`, Phase 6 falls back to a clearly tagged simulated staggered-adoption repository panel (`data_provenance = "simulated_did_panel"`).

---

## 6. Pipeline software tests (no results here)

The numbers previously listed in this section were produced from **synthetic** data (Phase 2 generator and the simulated repository panel). They are software tests, not findings, and have been removed from this README. The test outputs are kept, clearly labelled, in `tests/outputs_SYNTHETIC/`. Reported thesis results are only in `outputs/` and come only from the Stack Overflow Developer Survey files (see `outputs/results/provenance_audit.csv`).

---

## 7. Data sources, licence and attribution

This project uses the **Stack Overflow Developer Survey** public data for 2023, 2024 and 2025, published by Stack
Overflow at https://survey.stackoverflow.co/ and https://github.com/StackExchange/Survey. The survey databases are
made available under the **Open Database License (ODbL) v1.0** (https://opendatacommons.org/licenses/odbl/1-0/);
individual contents are under the **Database Contents License (DbCL) v1.0**
(https://opendatacommons.org/licenses/dbcl/1-0/).

- The 2025 analysis uses the **original 2025 release** (file dated 2025-08-08, SHA-256 `b10b4b63...c7abc9`). Stack
  Overflow replaced it in November 2025 with a second version (SHA-256 `2d1f6530...2baa`). Verification:
  `src/18_verify_official_sources.py` -> `outputs/results/provenance_official_sources.csv`.
- **No Stack Overflow data, raw or derived, is distributed in this repository.** `data/` is excluded
  by `.gitignore`. The harmonised and processed files are derived databases; if they are ever shared, they must be
  released under the ODbL with this attribution. To reproduce, download the official files and check them against
  the SHA-256 values above.
- The tables in `outputs/results/` and `outputs/tables/` and the figures in `outputs/figures/` are aggregate Produced Works under the ODbL and carry this
  attribution: *Contains information from the Stack Overflow Developer Survey 2023-2025, made available under the
  ODbL v1.0.*
