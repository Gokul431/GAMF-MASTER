# GAMF empirical analysis pipeline

Implements the frozen plan in [`analysis_plan.md`](../analysis_plan.md). Run every step from the repository
root with the project virtual environment.

| Step | Script | Objective | Data |
|---|---|---|---|
| 1 | `01_clean_survey.py` | Recoding, exclusions (logged), construct scores, firm aggregates, ICC | GAMF responses |
| 2 | `02_psychometrics.py` | O1: EFA/CFA split sample, alpha/CR/AVE, HTMT, invariance | GAMF responses |
| 3 | `03_profiles.py` | O2: GMM/LPA K = 2-6, selection rule, k-means comparison | GAMF firm level |
| 4 | `04_pls_sem.R` | O3: PLS-SEM with seminr (**primary estimator; needs R**) | GAMF firm level |
| 4b | `04b_pls_sem_python.py` | O3: same specification in Python (fallback, recorded deviation) | GAMF firm level |
| 5 | `05_so_harmonise.py` | SO 2025 coding: use, trust, gap; proposed harmonisation | SO 2025 |
| 6 | `06_benchmark.py` | O4: entropy-balanced benchmark (**blocked until mapping confirmed**) | both |
| 7 | `07_trust_gap.py` | O5: LightGBM + SHAP, GroupKFold by country | SO 2025 |
| 8 | `08_report.py` | Test log, results table, thesis tables, results report | all outputs |

## Running

```powershell
# Pipeline test on synthetic data (default). Every survey output is prefixed SYNTHETIC_.
$env:GAMF_DATA_MODE = "SYNTHETIC"
foreach ($s in "01_clean_survey","02_psychometrics","03_profiles","04b_pls_sem_python","05_so_harmonise","06_benchmark","07_trust_gap","08_report") {
  .venv\Scripts\python.exe "src\$s.py"
}

# Real questionnaire responses (one row per respondent, columns Q01-Q54 plus respondent and firm IDs)
$env:GAMF_DATA_MODE = "REAL"
$env:GAMF_SURVEY_PATH = "C:\path\to\export.xlsx"
$env:GAMF_ID_COL = "response_id"; $env:GAMF_FIRM_COL = "firm_id"   # column names in the export
# ...then run the same loop, and Rscript src\04_pls_sem.R once R + seminr are installed.
```

## Rules built into the code

- Raw files are copied once into `data/raw/` and set read-only; they are never modified.
- Seed 42 everywhere; thresholds and decision rules are constants copied from the plan.
- Every test is written to `outputs/results/<label>_<step>_tests.json`, whatever its outcome; step 8 merges them.
- In SYNTHETIC mode the generator's answer key (`true_latent_stratum`) is dropped before analysis.
- O4 refuses to run until `config/harmonisation_mapping.json` is confirmed by a dated amendment.
- Core estimators are checked: the CFA engine against semopy, gradients numerically, entropy balancing and
  Hedges' g against known values.
