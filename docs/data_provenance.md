# Data provenance, pre-registration timing and licence

*Text for Chapter 4, Section 4.1. Every statement below is backed by a file in this repository (in brackets). Times
are local time (IST, UTC+05:30) unless marked UTC.*

## 4.1.1 Data sources

All empirical results in this chapter come from the public Stack Overflow Developer Survey data for 2023, 2024 and
2025. No other response data were analysed. The GAMF organizational questionnaire
(`instruments/gamf_questionnaire/GAMF_Company_Survey_Questionnaire.csv`) was not administered, and no figure in this chapter is derived from questionnaire responses. Synthetic data, which were
used only to test the analysis software, are kept separately and are not reported
(`tests/outputs_SYNTHETIC/README.md`).

The identity of each data file was checked against an official Stack Overflow source by comparing SHA-256
fingerprints. The check was run on 24 November 2026 between 15:52 and 15:55 UTC
(`src/18_verify_official_sources.py`, `outputs/results/provenance_official_sources.csv`).

| Survey | File analysed (rows; SHA-256) | Official source compared | Result |
|---|---|---|---|
| 2023 | 89,184 rows; `828874a3...dbcff410c` | Stack Overflow survey archive, https://github.com/StackExchange/Survey/tree/main/packages/archive/2023 (file fingerprint from the archive's Git LFS pointer) | Identical |
| 2024 | 65,437 rows; `7f2c2dbf...4f5cbe49` | https://github.com/StackExchange/Survey/tree/main/packages/archive/2024 | Identical |
| 2025 | 49,123 rows; `b10b4b63...95843c7abc9` | Original release, https://survey.stackoverflow.co/datasets/stack-overflow-developer-survey-2025.zip, as captured by the Internet Archive on 16 September 2025 and 24 October 2025 (CSV dated 8 August 2025) | Identical |

**The 2025 file is the original release, not the current one.** In November 2025 Stack Overflow replaced the 2025
file with a second version. That version is the one now in the archive
(https://github.com/StackExchange/Survey/tree/main/packages/archive/2025; Internet Archive capture of 30 November
2025). It has 49,191 rows (68 more), two additional columns (`JobSatPoints_2`, `JobSatPoints_3`) and 19 changed
values of `ConvertedCompYearly`; all 49,123 respondents of the original release are present in it unchanged in
every other column. None of the changed or added columns is used in this analysis. The 68 added respondents
include 49 professional developers (37,467 versus 37,418).

**Published response totals.** Stack Overflow's methodology pages state "65,437 responses from 185 countries are
used in these survey results" for 2024 (https://survey.stackoverflow.co/2024/methodology), matching the 2024 file.
For 2025 the methodology page states "49,009 responses from 177 countries are used in these survey results"
(https://survey.stackoverflow.co/2025/methodology), which is 114 fewer than the original public file and 182 fewer
than the current one. Stack Overflow does not explain the difference. This thesis uses the public file, not the
subset behind Stack Overflow's own published charts, so its percentages may differ slightly from Stack Overflow's.
For 2023 the results page (https://survey.stackoverflow.co/2023/) labels its tables "89,184 responses"; the 2023
methodology text could not be retrieved, and identity of the 2023 file rests on the fingerprint check above.
All pages were read on 24 November 2026.

Fielding and release dates (Stack Overflow archive index,
https://github.com/StackExchange/Survey/blob/main/packages/archive/README.md): 2023 opened 8 May, closed 19 May,
released 13 June 2023; 2024 opened 20 May, closed 20 June, released 24 July 2024 (the 2024 methodology page gives
the opening date as 19 May); 2025 opened 29 May, closed 23 June, released 29 July 2025.

The researcher's copies were added to the project on 24 November 2026 (2025 files at 18:22, 2023 and 2024 files at
20:03). The version analysed is established by the fingerprint check above, independently of when the files were
downloaded.

**Analysis sample.** Respondents answering "I am a developer by profession" (`MainBranch`): 67,237 (2023), 50,207
(2024) and 37,418 (2025). Every respondent in the 2025 analysis file was matched to the raw file by `ResponseId`,
and the 2023-2025 trend files were rebuilt from the raw files with identical sample sizes and means
(`src/17_provenance_audit.py`, `outputs/results/provenance_audit.csv`). Sample sizes of the individual analyses: RO1 9,387
(EFA half 4,693; CFA half 4,694; invariance 7,722); RO2 23,279; RO3 9,016; RO4 615 services and 14,968 product
professionals (13,512 respondents in the main comparison); RO5 25,690 (2025), 28,087 (2024), 46,859 (2023).

## 4.1.2 Pre-registration timing

The analysis plan and its amendments are version-controlled in git. The commit times and the times the result
files were written are:

| Time (24 Nov 2026) | Event | Evidence |
|---|---|---|
| 18:57:59 | Analysis plan frozen (original objectives O1-O5) | commit `380e587` |
| 19:11 | Software test of the questionnaire pipeline on **synthetic** data | `tests/outputs_SYNTHETIC/` |
| 19:12-19:13 | Original O5 (trust-use gap, H5a-H5b) run on SO 2025 under the frozen plan | `outputs/results/SO2025_O5_*` |
| 19:16:37 | **Amendment 1** (software deviations: R unavailable, invariance estimator, Q2/SRMR variants) | commit `8624e8a` |
| 20:06:10 | **Amendment 2** (reframing to developer-level RO1-RO5) | commit `bcf3990` |
| 20:06:52 | RO1-RO5 analysis variables first built | `data/processed/SO2025_reframed.parquet` |
| 20:07-20:37 | RO1-RO5 results written | `outputs/results/SO2025_RO*`, `outputs/results/SO2023-25_RO5_*` |
| 20:14:58 | Post-hoc users-only trust table (not pre-registered, labelled post-hoc) | `outputs/results/SO2023-25_RO5_posthoc_users_only_trust.csv` |
| 20:52:13 | **Amendment 3** (expert-panel protocol) | commit `e83d8bd` |

What this establishes, and what it does not:

- The original plan was frozen before any outcome analysis. H5a and H5b were run under it.
- **Amendment 1 was committed three minutes after the original O5 results and the synthetic software test were
  produced.** Its content concerns only estimation software for the questionnaire analyses (O1, O3), which were
  never run on real data; it does not change O5. This is nevertheless reported as an amendment made after results
  existed.
- **Amendment 2 was written after the original O5 results had been seen.** The amendment itself discloses this and
  lists what had been seen (O5 results and marginal frequencies of the new variables). It was committed before any
  RO1-RO4 variable was built or analysed (20:06:10 vs 20:06:52). H5a and H5b keep their original specification.
- **Amendment 3 was committed after all RO1-RO5 results existed.** It concerns only the expert-panel study, for
  which no data exist; it does not change any RO1-RO5 hypothesis or rule.
- Deviations decided during the RO1-RO5 analysis are listed in the Deviations section of
  `outputs/results_report.md`: in H5c, `Industry` was excluded because
  it defines the two groups; in RO4 the bootstrap keeps the entropy-balancing weights fixed.
- **Limits of this evidence.** The RO1-RO5 analysis scripts were written and run between 20:07 and 20:37 and were
  not edited after their results were produced (file modification times and the session log), but they were not
  committed to git before running, so git does not independently record the code version. All commits are in a
  local repository and use the researcher's computer clock; they were not deposited with an independent registry
  (e.g. OSF) before the analysis. The timing is therefore self-documented, not independently certified.
  The public code repository (https://github.com/Gokul431/GAMF-MASTER) was created on 29 November 2026 from
  a single snapshot commit; the commit IDs in this section refer to the researcher's local repository, which is
  retained as the record of the pre-registration timeline.

## 4.1.3 Licence and attribution

The Stack Overflow Developer Survey databases are made available by Stack Overflow under the Open Database License
(ODbL) v1.0, with individual contents under the Database Contents License (DbCL) v1.0 (https://survey.stackoverflow.co/;
licence text: https://opendatacommons.org/licenses/odbl/1-0/). The tables and figures in this thesis are aggregate
Produced Works and carry the attribution: *"Contains information from the Stack Overflow Developer Survey
2023-2025, made available under the ODbL v1.0."* The derived analysis files (harmonised and processed respondent-level
data) are not distributed with this thesis or its code repository; anyone can recreate them from the official files
using the published code and the SHA-256 values above. If they are shared in future, they will be released under
the ODbL.
