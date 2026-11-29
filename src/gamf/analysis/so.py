"""Stack Overflow Developer Survey preparation for the reframed objectives (analysis_plan.md, Amendment 2).

All codings below are copied from the amendment; change them only through a new dated amendment.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from gamf.analysis.common import RAW_DIR, ROOT, make_read_only

SOURCES = {
    2025: ROOT / "data" / "external" / "stackoverflow_2025",
    2024: ROOT / "data" / "external" / "stackoverflow_2024",
    2023: ROOT / "data" / "external" / "stackoverflow_2023",
}
PROFESSIONAL = "I am a developer by profession"
TRUST_COL = {2023: "AIBen", 2024: "AIAcc", 2025: "AIAcc"}  # codebook: trust item name differs in 2023

USE_CODES = {"Yes, I use AI tools daily": 4, "Yes, I use AI tools weekly": 3,
             "Yes, I use AI tools monthly or infrequently": 2, "No, but I plan to soon": 1, "No, and I don't plan to": 0}
TRUST_CODES = {"Highly trust": 4, "Somewhat trust": 3, "Neither trust nor distrust": 2, "Somewhat distrust": 1, "Highly distrust": 0}
SENT_CODES = {"Very favorable": 4, "Favorable": 3, "Indifferent": 2, "Unfavorable": 1, "Very unfavorable": 0}
AGENT_CODES = {"Yes, I use AI agents at work daily": 4, "Yes, I use AI agents at work weekly": 3,
               "Yes, I use AI agents at work monthly or infrequently": 2,
               "No, I use AI exclusively in copilot/autocomplete mode": 1, "No, but I plan to": 0, "No, and I don't plan to": 0}
LIKERT5 = {"Strongly disagree": 1, "Somewhat disagree": 2, "Neutral": 3, "Somewhat agree": 4, "Strongly agree": 5}
TOOL_LEVELS = {"Currently mostly AI": 2, "Currently partially AI": 1, "Plan to mostly use AI": 0,
               "Plan to partially use AI": 0, "Don't plan to use AI for this task": 0}
SERVICES, PRODUCT = "Computer Systems Design and Services", "Software Development"
INFOSEC_TEXT = "My company's IT and/or InfoSec teams have strict rules"
PRIMARY = ["Age", "EdLevel", "WorkExp", "YearsCode", "DevType", "OrgSize", "ICorPM", "RemoteWork", "Industry", "LearnCodeAI"]
COMMON = ["Age", "EdLevel", "WorkExp", "YearsCode", "DevType", "OrgSize", "ICorPM", "RemoteWork", "Industry"]
NUMERIC = {"WorkExp", "YearsCode"}
ORG_BAND = {"Less than 20 employees": "Small", "20 to 99 employees": "Small", "100 to 499 employees": "Medium",
            "500 to 999 employees": "Medium", "1,000 to 4,999 employees": "Large", "5,000 to 9,999 employees": "Large",
            "10,000 or more employees": "Large"}


def raw_path(year: int) -> "Path":  # noqa: F821
    dst_dir = RAW_DIR / f"so{year}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in ("survey_results_public.csv", "survey_results_schema.csv"):
        dst = dst_dir / f
        if not dst.exists():
            shutil.copyfile(SOURCES[year] / f, dst)
            make_read_only(dst)
    return dst_dir / "survey_results_public.csv"


def reshape_matrix(df: pd.DataFrame, prefix: str, levels: dict[str, float], exclude: tuple[str, ...] = ("Write in",)) -> pd.DataFrame:
    """Turn level-columns (each holding ';'-joined statements) into one column per statement with the level code."""
    out: dict[str, pd.Series] = {}
    for level, code in levels.items():
        col = prefix + level
        if col not in df.columns:
            continue
        exploded = df[col].dropna().astype(str).str.split(";").explode().str.strip()
        for stmt, idx in exploded.groupby(exploded).groups.items():
            if any(stmt.startswith(e) for e in exclude) or not stmt:
                continue
            s = out.setdefault(stmt, pd.Series(np.nan, index=df.index))
            s.loc[idx] = code
    return pd.DataFrame(out, index=df.index)


def short_names(cols: list[str], tag: str) -> dict[str, str]:
    return {c: f"{tag}{i + 1}" for i, c in enumerate(sorted(cols))}


def prepare_2025() -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    df = pd.read_csv(raw_path(2025), low_memory=False)
    pro = df[df["MainBranch"] == PROFESSIONAL].copy()
    out = pro[["ResponseId", "Country"] + PRIMARY + ["AIThreat", "AIComplex", "AIAgents", "JobSat"]].copy()
    out["USE"] = pro["AISelect"].map(USE_CODES)
    out["TRUST"] = pro["AIAcc"].map(TRUST_CODES)
    out["SENT"] = pro["AISent"].map(SENT_CODES)
    out["AGENT"] = pro["AIAgents"].map(AGENT_CODES)
    for c in ("USE", "TRUST", "SENT", "AGENT"):
        unmapped = pro[{"USE": "AISelect", "TRUST": "AIAcc", "SENT": "AISent", "AGENT": "AIAgents"}[c]].notna() & out[c].isna()
        bad = set(pro.loc[unmapped, {"USE": "AISelect", "TRUST": "AIAcc", "SENT": "AISent", "AGENT": "AIAgents"}[c]]) - {"Unsure"}
        if bad:
            raise SystemExit(f"Unmapped {c} categories: {bad}")
    out["use01"], out["trust01"] = out["USE"] / 4, out["TRUST"] / 4
    out["gap"] = out["use01"] - out["trust01"]

    tools = reshape_matrix(pro, "AITool", TOOL_LEVELS)
    any_tool = tools.notna().any(axis=1)
    out["SDLC"] = (tools.fillna(0).sum(axis=1) / (2 * tools.shape[1])).where(any_tool)
    impact = reshape_matrix(pro, "AIAgentImpact", LIKERT5)
    barrier = reshape_matrix(pro, "AIAgentChallenges", LIKERT5)
    names = {"IMPACT": short_names(list(impact.columns), "IMP"), "BARRIER": short_names(list(barrier.columns), "BAR"),
             "SDLC_tasks": {t: t for t in tools.columns}}
    out = out.join(impact.rename(columns=names["IMPACT"])).join(barrier.rename(columns=names["BARRIER"]))
    infosec = [c for c in barrier.columns if c.startswith(INFOSEC_TEXT)]
    out["INFOSEC"] = barrier[infosec[0]]
    out["JOBSAT"] = pd.to_numeric(pro["JobSat"], errors="coerce")
    out["org_band"] = pro["OrgSize"].map(ORG_BAND)
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["group"] = np.select([pro["Industry"] == SERVICES, pro["Industry"] == PRODUCT], ["Services", "Product"], "Other")
    return out.reset_index(drop=True), names


def prepare_harmonised(year: int) -> pd.DataFrame:
    """Harmonised trust-use gap for the RO5 stability check (2023-2025)."""
    path = raw_path(year)
    cols = pd.read_csv(path, nrows=0).columns
    use = ["MainBranch", "Country", "AISelect", TRUST_COL[year]] + [c for c in COMMON if c in cols]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    df = df[df["MainBranch"] == PROFESSIONAL].copy()
    sel = df["AISelect"].astype("string")
    conds = [sel.str.startswith("Yes"), sel == "No, but I plan to soon", sel == "No, and I don't plan to"]
    df["use_h"] = np.select([c.fillna(False).to_numpy(dtype=bool) for c in conds], [1.0, 0.5, 0.0], np.nan)
    df["trust01"] = df[TRUST_COL[year]].map(TRUST_CODES) / 4
    df["gap_h"] = df["use_h"] - df["trust01"]
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["year"] = year
    return df.dropna(subset=["gap_h", "Country"]).reset_index(drop=True)


# --- descriptive comparison helpers (RO4) -------------------------------------------------------------
def entropy_balance(X_target: np.ndarray, X_source: np.ndarray) -> np.ndarray:
    """Hainmueller (2012): weights on source rows so that weighted means equal target means."""
    target = X_target.mean(axis=0)
    Z = X_source - target

    def dual(lam: np.ndarray) -> tuple[float, np.ndarray]:
        a = Z @ lam
        w = np.exp(a - a.max())
        s = w.sum()
        return np.log(s) + a.max(), (Z * w[:, None]).sum(axis=0) / s

    res = minimize(dual, np.zeros(Z.shape[1]), jac=True, method="BFGS", options={"maxiter": 2000, "gtol": 1e-10})
    a = Z @ res.x
    w = np.exp(a - a.max())
    return w / w.sum()


def hedges_g(x: np.ndarray, y: np.ndarray, wy: np.ndarray) -> float:
    my = np.sum(wy * y)
    vy = np.sum(wy * (y - my) ** 2)
    n_eff = 1.0 / np.sum(wy**2)
    nx = len(x)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (n_eff - 1) * vy) / (nx + n_eff - 2))
    j = 1 - 3 / (4 * (nx + n_eff) - 9)
    return float(j * (x.mean() - my) / sp)
