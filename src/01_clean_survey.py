"""Step 1 - Load, recode and clean the GAMF questionnaire responses (analysis_plan.md sections 1-2).

SYNTHETIC mode: generates the pipeline-test data set with the project generator (seed 42) and stores it as
data/raw/SYNTHETIC_gamf_survey_raw.csv (read-only). REAL mode: copies GAMF_SURVEY_PATH into data/raw/.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from gamf.analysis.common import (
    CONSTRUCTS,
    FIRM_COL,
    ID_COL,
    LIKERT_ITEMS,
    NA_TOKEN,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    SURVEY_LABEL,
    SURVEY_PATH,
    TestLog,
    codebook_options,
    ensure_dirs,
    make_read_only,
    save_table,
)

LONGSTRING_LIMIT = 20
MAX_MISSING_SHARE = 0.50


def acquire_raw() -> pd.DataFrame:
    ensure_dirs()
    if SURVEY_LABEL == "SYNTHETIC":
        raw_path = RAW_DIR / "SYNTHETIC_gamf_survey_raw.csv"
        if not raw_path.exists():
            from gamf.config import PROCESSED_DIR as GEN_DIR
            from gamf.data.synthetic import generate_synthetic_survey

            generate_synthetic_survey(seed=SEED, save_outputs=True)
            shutil.copyfile(GEN_DIR / "synthetic_survey_raw.csv", raw_path)
            make_read_only(raw_path)
        df = pd.read_csv(raw_path, dtype=str, keep_default_na=False, na_values=[""])
        # The generator's answer key must never enter the analysis.
        return df.drop(columns=[c for c in ("true_latent_stratum", "is_synthetic") if c in df.columns])

    if not SURVEY_PATH:
        raise SystemExit("REAL mode requires GAMF_SURVEY_PATH pointing to the questionnaire export.")
    src = pd.io.common.stringify_path(SURVEY_PATH)
    raw_path = RAW_DIR / f"REAL_{pd.io.common.os.path.basename(src)}"
    if not raw_path.exists():
        shutil.copyfile(src, raw_path)
        make_read_only(raw_path)
    reader = pd.read_excel if raw_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv
    return reader(raw_path, dtype=str, keep_default_na=False, na_values=[""])


def recode_likert(df: pd.DataFrame, log_rows: list[dict]) -> pd.DataFrame:
    out = df.copy()
    for q in LIKERT_ITEMS:
        if q not in out.columns:
            raise SystemExit(f"Codebook item {q} missing from the data; stop and check the item mapping.")
        s = out[q].astype("string").str.strip()
        s = s.mask(s == NA_TOKEN)
        num = pd.to_numeric(s, errors="coerce").astype("float64")
        bad = s.notna() & (num.isna() | ~num.isin([1, 2, 3, 4, 5]))
        for rid in out.loc[bad, ID_COL]:
            log_rows.append({"response_id": rid, "step": "recode", "reason": f"{q}: value outside 1-5 set to missing"})
        out[q] = num.where(num.isin([1, 2, 3, 4, 5]))
    return out


def longest_run(values: np.ndarray) -> int:
    best = run = 0
    prev = None
    for v in values:
        if np.isnan(v):
            prev, run = None, 0
            continue
        run = run + 1 if v == prev else 1
        prev = v
        best = max(best, run)
    return best


def apply_exclusions(df: pd.DataFrame, log_rows: list[dict]) -> pd.DataFrame:
    dup = df[ID_COL].duplicated(keep="first")
    for rid in df.loc[dup, ID_COL]:
        log_rows.append({"response_id": rid, "step": "exclusion", "reason": "duplicate response ID"})
    df = df.loc[~dup]

    items = df[LIKERT_ITEMS].to_numpy(dtype=float)
    miss_share = np.isnan(items).mean(axis=1)
    runs = np.array([longest_run(r) for r in items])
    answered_sd = np.array([np.nanstd(r) if np.sum(~np.isnan(r)) > 1 else np.nan for r in items])

    keep = np.ones(len(df), dtype=bool)
    for i, rid in enumerate(df[ID_COL]):
        if miss_share[i] > MAX_MISSING_SHARE:
            log_rows.append({"response_id": rid, "step": "exclusion", "reason": f"{miss_share[i]:.0%} of Q07-Q48 missing"})
            keep[i] = False
        elif runs[i] >= LONGSTRING_LIMIT:
            log_rows.append({"response_id": rid, "step": "exclusion", "reason": f"longstring {runs[i]} >= {LONGSTRING_LIMIT}"})
            keep[i] = False
        elif answered_sd[i] == 0:
            log_rows.append({"response_id": rid, "step": "exclusion", "reason": "all answered Q07-Q48 identical"})
            keep[i] = False
    out = df.loc[keep].copy()
    out["longstring"] = runs[keep]
    out["missing_share"] = miss_share[keep]
    return out


def construct_scores(df: pd.DataFrame) -> pd.DataFrame:
    scores = {}
    for c, items in CONSTRUCTS.items():
        block = df[items]
        enough = block.notna().mean(axis=1) >= 0.5
        scores[c] = block.mean(axis=1).where(enough)
    return pd.DataFrame(scores, index=df.index)


def impute_items(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Person-mean imputation within construct (>= 50% of the construct's items present)."""
    out = df[LIKERT_ITEMS].copy()
    for c, items in CONSTRUCTS.items():
        block = out[items]
        enough = block.notna().mean(axis=1) >= 0.5
        row_mean = block.mean(axis=1)
        filled = block.apply(lambda col: col.fillna(row_mean))
        out.loc[enough, items] = filled.loc[enough]
    complete = out.notna().all(axis=1)
    return out.loc[complete], int((~complete).sum())


def icc_table(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = df[FIRM_COL]
    for c in scores.columns:
        d = pd.DataFrame({"g": groups, "y": scores[c]}).dropna()
        k_bar = d.groupby("g").size().mean()
        grand = d["y"].mean()
        gm = d.groupby("g")["y"].agg(["mean", "size"])
        ssb = float((gm["size"] * (gm["mean"] - grand) ** 2).sum())
        ssw = float(((d["y"] - d.groupby("g")["y"].transform("mean")) ** 2).sum())
        dfb, dfw = len(gm) - 1, len(d) - len(gm)
        msb, msw = ssb / dfb, ssw / dfw
        icc1 = (msb - msw) / (msb + (k_bar - 1) * msw)
        icc2 = (msb - msw) / msb
        rows.append({"construct": c, "n_respondents": len(d), "n_firms": len(gm), "ICC1": icc1, "ICC2": icc2})
    return pd.DataFrame(rows)


def size_band(series: pd.Series) -> pd.Series:
    opts = codebook_options("Q04")
    mapping = {o: "Small" for o in opts[0:2]} | {o: "Medium" for o in opts[2:4]} | {o: "Large" for o in opts[4:6]}
    return series.map(mapping)


def main() -> None:
    log = TestLog("O0_cleaning", SURVEY_LABEL)
    excl: list[dict] = []
    raw = acquire_raw()
    n_raw = len(raw)
    df = recode_likert(raw, excl)
    df = apply_exclusions(df, excl)
    scores = construct_scores(df)
    resp = pd.concat([df, scores], axis=1)
    resp["size_band"] = size_band(resp["Q04"])

    items_imp, n_incomplete = impute_items(df.set_index(ID_COL))
    items_imp = items_imp.join(resp.set_index(ID_COL)[[FIRM_COL, "size_band"]])

    firm = resp.groupby(FIRM_COL)[list(CONSTRUCTS)].mean()
    firm_items = resp.groupby(FIRM_COL)[LIKERT_ITEMS].mean()
    firm_n = resp.groupby(FIRM_COL).size().rename("n_respondents")
    firm = firm.join(firm_n).join(resp.groupby(FIRM_COL)["size_band"].first())
    firm_items = firm_items.join(firm_n)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    resp.to_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_respondents_clean.parquet", index=False)
    items_imp.reset_index().to_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_items_imputed.parquet", index=False)
    firm.reset_index().to_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_firm_scores.parquet", index=False)
    firm_items.reset_index().to_parquet(PROCESSED_DIR / f"{SURVEY_LABEL}_firm_items.parquet", index=False)
    # CSV copies for 04_pls_sem.R (avoids an R parquet dependency)
    firm_items.reset_index().to_csv(PROCESSED_DIR / f"{SURVEY_LABEL}_firm_items.csv", index=False)
    items_imp.reset_index().to_csv(PROCESSED_DIR / f"{SURVEY_LABEL}_items_imputed.csv", index=False)

    excl_df = pd.DataFrame(excl, columns=["response_id", "step", "reason"])
    save_table(excl_df, "exclusion_log")
    desc = scores.describe().T.reset_index().rename(columns={"index": "construct"})
    save_table(desc, "descriptives_constructs")
    save_table(icc_table(resp, scores), "icc_within_firm")
    flow = pd.DataFrame(
        [
            {"stage": "raw responses", "n": n_raw},
            {"stage": "excluded (all rules)", "n": int((excl_df["step"] == "exclusion").sum())},
            {"stage": "analysed respondents", "n": len(resp)},
            {"stage": "complete item vectors for EFA/CFA", "n": len(items_imp)},
            {"stage": "incomplete after imputation rule (excluded from EFA/CFA only)", "n": n_incomplete},
            {"stage": "firms", "n": int(resp[FIRM_COL].nunique())},
        ]
    )
    save_table(flow, "sample_flow")
    for _, r in flow.iterrows():
        log.add(objective="Data", hypothesis="-", test=f"sample flow: {r['stage']}", estimate=r["n"], status="descriptive")
    log.save()
    print(flow.to_string(index=False))


if __name__ == "__main__":
    main()
