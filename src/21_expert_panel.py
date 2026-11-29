"""Analyse the returned GAMF expert-panel workbooks (Amendment 3, EH1-EH7). Label: EXPERT.

Reads data/raw/expert_panel/*.xlsx (one workbook per expert; a file named *revised* supersedes the same
expert's original). Stops without writing anything if no returned workbooks exist: it never creates,
imputes or simulates responses.
"""

from __future__ import annotations

import sys

import pandas as pd

from gamf.analysis.common import RAW_DIR, TestLog, save_table
from gamf.analysis.expert import (MIN_CONSISTENT, MIN_EXPERTS, ahp_analysis, cvi, eligibility, expert_matrices, inconsistent_pairs,
                                  read_panel, s_cvi, seed_rng, weights_table)

LABEL = "EXPERT"
FOLDER = RAW_DIR / "expert_panel"
NA = "not tested (data unavailable)"


def main() -> int:
    if not FOLDER.exists() or not any(FOLDER.glob("*.xlsx")):
        print(f"STOP: no returned expert workbooks in {FOLDER}. Nothing was analysed and no output was written.")
        return 2
    panel = read_panel(FOLDER)
    for p in panel.problems:
        print("PROBLEM:", p)
    log = TestLog("expert_panel", LABEL)
    prof = eligibility(panel.profile)
    save_table(panel.files, "files_used", LABEL)
    save_table(prof.drop(columns=["consent"]), "panel_profile", LABEL)
    ok = set(prof.loc[prof["eligible"], "expert_id"])
    n = len(ok)
    log.add(objective="EXPERT", hypothesis="-", test="Eligible experts", estimate=n, status="descriptive",
            notes=f"returned={len(prof)}; ineligible={len(prof) - n}; unreadable files={len(panel.problems)}")

    keep = lambda df: df[df["expert_id"].isin(ok)]  # noqa: E731
    complete = set.intersection(*[set(keep(x).dropna(subset=[c]).groupby("expert_id").size().index)
                                  for x, c in ((panel.dims, "relevance"), (panel.items, "relevance"), (panel.levels, "fit"))]) if n else set()
    decide = len(complete) >= MIN_EXPERTS

    # EH1-EH3 content validity -------------------------------------------------------------------------
    dim_t = cvi(keep(panel.dims), "dimension", "relevance")
    rel_t = cvi(keep(panel.items), "item", "relevance")
    cla_t = cvi(keep(panel.items), "item", "clarity").rename(columns=lambda c: c if c == "item" else f"clarity_{c}")
    item_t = rel_t.merge(cla_t, on="item", how="outer")
    lev_t = cvi(keep(panel.levels), "level", "fit")
    for t, stem in ((dim_t, "dimension_cvi"), (item_t, "item_cvi"), (lev_t, "level_cvi")):
        save_table(t, stem, LABEL)
    if len(dim_t):
        k = int((dim_t["I_CVI"] >= 0.78).sum())
        log.add(objective="EXPERT", hypothesis="EH1", test="Dimension relevance I-CVI >= .78", estimate=k, criterion="all 7 supported; 5-6 partial",
                status=("supported" if k == 7 else "partially supported" if k >= 5 else "not supported") if decide else NA, n=len(complete),
                notes=f"{k}/7 dimensions meet I-CVI >= .78")
    if len(rel_t):
        ave, ua = s_cvi(rel_t)
        log.add(objective="EXPERT", hypothesis="EH2", test="Item relevance S-CVI/Ave", estimate=ave, criterion=">= .90 supported; .80-.89 partial",
                status=("supported" if ave >= .90 else "partially supported" if ave >= .80 else "not supported") if decide else NA, n=len(complete),
                notes=f"S-CVI/UA={ua:.3f}; items retain={int((rel_t['decision'] == 'retain').sum())}, revise={int((rel_t['decision'] == 'revise').sum())}, "
                      f"remove candidates={int((rel_t['decision'] == 'candidate for removal').sum())}")
        share = float((cla_t["clarity_I_CVI"] >= 0.78).mean())
        log.add(objective="EXPERT", hypothesis="EH3", test="Share of items with clarity I-CVI >= .78", estimate=share, criterion=">= .80 supported; .60-.79 partial",
                status=("supported" if share >= .80 else "partially supported" if share >= .60 else "not supported") if decide else NA, n=len(complete))
    ov = panel.overall[panel.overall["expert_id"].isin(ok)]
    yes = float(ov["levels_ordered_and_distinct"].astype(str).str.strip().str.lower().eq("yes").mean()) if len(ov) else float("nan")
    if len(lev_t):
        kl = int((lev_t["I_CVI"] >= 0.78).sum())
        full, part = kl == 5 and yes >= .80, kl >= 3 or yes >= .60
        log.add(objective="EXPERT", hypothesis="EH4", test="Level descriptors I-CVI and ordering", estimate=kl,
                criterion="all 5 I-CVI >= .78 AND >= 80% Yes; partial: >= 3 descriptors or >= 60% Yes",
                status=("supported" if full else "partially supported" if part else "not supported") if decide else NA, n=len(complete),
                notes=f"{kl}/5 descriptors meet I-CVI >= .78; ordered-and-distinct Yes = {yes:.2f}")
    save_table(ov[["expert_id", "missing_dimension", "general_comments", "consent_to_quote"]], "open_answers", LABEL)

    # EH5-EH7 Fuzzy AHP ------------------------------------------------------------------------------------
    mats, probs = expert_matrices(keep(panel.pairwise))
    for p in probs:
        print("PAIRWISE PROBLEM:", p)
    res = ahp_analysis(mats, seed_rng()) if mats else {"cr": {}, "consistent": []}
    save_table(pd.DataFrame([{"expert_id": e, "CR": cr, "consistent": cr < .10} for e, cr in res["cr"].items()]), "ahp_consistency", LABEL)
    fb = [inconsistent_pairs(mats[e]).assign(expert_id=e) for e, cr in res["cr"].items() if cr >= .10]
    if fb:
        save_table(pd.concat(fb), "ahp_revision_requests", LABEL)
    nc = len(res["consistent"])
    decide_ahp = nc >= MIN_CONSISTENT
    if mats:
        share = nc / len(mats)
        agg_cr = res.get("agg_cr", float("nan"))
        a, b = share >= .70, agg_cr < .10
        log.add(objective="EXPERT", hypothesis="EH5", test="Judgment consistency", estimate=share, criterion=">= 70% experts CR < .10 AND aggregated CR < .10",
                status=("supported" if a and b else "partially supported" if a or b else "not supported") if decide_ahp else NA, n=len(mats),
                notes=f"{nc}/{len(mats)} consistent; aggregated CR={agg_cr:.4f}")
    if "w" in res:
        w, chi, p = res["kendall"]
        log.add(objective="EXPERT", hypothesis="EH6", test="Kendall's W on expert priority vectors", estimate=w, p_value=p, criterion="p < .05 and W >= .30; partial if W < .30",
                status=("supported" if p < .05 and w >= .30 else "partially supported" if p < .05 else "not supported") if decide_ahp else NA, n=nc,
                notes=f"chi2={chi:.3f}")
        wt = weights_table(res)
        save_table(wt, "fuzzy_ahp_weights", LABEL)
        kx = int(wt["ci_excludes_equal_weight"].sum())
        log.add(objective="EXPERT", hypothesis="EH7", test="Any dimension weight CI excludes 1/7", estimate=kx, criterion=">= 1 dimension",
                status=("supported" if kx >= 1 else "not supported") if decide_ahp else NA, n=nc,
                notes="weights: " + ", ".join(f"{d}={x:.3f}" for d, x in zip(wt["dimension"], wt["fuzzy_ahp_weight"])))
    for h in ("EH1", "EH2", "EH3", "EH4", "EH5", "EH6", "EH7"):
        if not any(r.hypothesis == h for r in log.records):
            log.add(objective="EXPERT", hypothesis=h, test="(no usable data)", status=NA)
    log.save()
    print(pd.DataFrame([vars(r) for r in log.records])[["hypothesis", "test", "estimate", "status", "notes"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
