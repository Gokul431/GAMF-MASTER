"""Step 5 - Stack Overflow 2025: copy raw files read-only, apply the frozen codings (analysis_plan.md s.1-2).

Outputs data/processed/SO2025_professionals.parquet with use, trust, gap, the O5 predictors and the
PROPOSED role/experience harmonisation bands from config/harmonisation_mapping.json (unconfirmed).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from gamf.analysis.common import CONFIG_DIR, PROCESSED_DIR, RAW_DIR, SO_LABEL, SO_SOURCE_DIR, TestLog, ensure_dirs, make_read_only, save_table

USE_CODES = {
    "Yes, I use AI tools daily": 4, "Yes, I use AI tools weekly": 3, "Yes, I use AI tools monthly or infrequently": 2,
    "No, but I plan to soon": 1, "No, and I don't plan to": 0,
}
TRUST_CODES = {"Highly trust": 4, "Somewhat trust": 3, "Neither trust nor distrust": 2, "Somewhat distrust": 1, "Highly distrust": 0}
PRIMARY = ["Age", "EdLevel", "WorkExp", "YearsCode", "DevType", "OrgSize", "ICorPM", "RemoteWork", "Industry", "LearnCodeAI"]
EXPLORATORY = ["AIThreat", "AIComplex", "AIAgents"]
PROFESSIONAL = "I am a developer by profession"


def main() -> None:
    ensure_dirs()
    log = TestLog("O5_so_harmonise", SO_LABEL)
    raw_dir = RAW_DIR / "so2025"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for f in ("survey_results_public.csv", "survey_results_schema.csv"):
        dst = raw_dir / f
        if not dst.exists():
            shutil.copyfile(SO_SOURCE_DIR / f, dst)
            make_read_only(dst)

    cols = ["ResponseId", "MainBranch", "Country", "AISelect", "AIAcc"] + PRIMARY + EXPLORATORY
    so = pd.read_csv(raw_dir / "survey_results_public.csv", usecols=cols, low_memory=False)
    n_all = len(so)
    pro = so[so["MainBranch"] == PROFESSIONAL].copy()
    pro["use"] = pro["AISelect"].map(USE_CODES) / 4
    pro["trust"] = pro["AIAcc"].map(TRUST_CODES) / 4
    unmapped_use = pro["AISelect"].notna() & pro["use"].isna()
    unmapped_trust = pro["AIAcc"].notna() & pro["trust"].isna()
    if unmapped_use.any() or unmapped_trust.any():
        raise SystemExit("Unmapped AISelect/AIAcc categories found; stop and check the codebook.")
    analysed = pro.dropna(subset=["use", "trust", "Country"]).copy()
    analysed["gap"] = analysed["use"] - analysed["trust"]
    for c in ("WorkExp", "YearsCode"):
        analysed[c] = pd.to_numeric(analysed[c], errors="coerce")

    mapping = json.loads((CONFIG_DIR / "harmonisation_mapping.json").read_text(encoding="utf-8"))
    role_of = {d: k for k, v in mapping["role"].items() for d in v["so_DevType"]}
    analysed["role_harmonised_PROPOSED"] = analysed["DevType"].map(role_of).fillna("Other")
    bands = mapping["experience"]["bands"]
    def band(x: float) -> str | float:
        for name, (lo, hi) in bands.items():
            if lo <= x <= hi:
                return name
        return np.nan
    analysed["experience_band_PROPOSED"] = analysed["WorkExp"].map(band)

    analysed.to_parquet(PROCESSED_DIR / "SO2025_professionals.parquet", index=False)
    flow = pd.DataFrame([
        {"stage": "SO 2025 respondents", "n": n_all},
        {"stage": "professional developers", "n": len(pro)},
        {"stage": "with AISelect, AIAcc and Country (O5 sample)", "n": len(analysed)},
        {"stage": "countries", "n": int(analysed["Country"].nunique())},
    ])
    save_table(flow, "O5_sample_flow", SO_LABEL)
    desc = analysed[["use", "trust", "gap"]].describe().T.reset_index().rename(columns={"index": "variable"})
    save_table(desc, "O5_use_trust_gap_descriptives", SO_LABEL)
    for _, r in flow.iterrows():
        log.add(objective="O5", hypothesis="-", test=f"sample flow: {r['stage']}", estimate=r["n"], status="descriptive")
    for _, r in desc.iterrows():
        log.add(objective="O5", hypothesis="-", test=f"mean {r['variable']} (0-1 scale)", estimate=r["mean"], status="descriptive", n=int(r["count"]),
                notes=f"sd={r['std']:.3f}")
    log.save()
    print(flow.to_string(index=False))
    print(desc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
