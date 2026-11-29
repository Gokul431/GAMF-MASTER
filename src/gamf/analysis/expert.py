"""GAMF expert-panel validation (analysis_plan.md, Amendment 3).

Content validity (I-CVI, S-CVI, modified kappa) of the 7 dimensions, 30 items and 5 level descriptors, and
expert-based Fuzzy AHP weights of the dimensions. Works only on returned expert workbooks; it never creates,
imputes or simulates responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from gamf.analysis.common import CODEBOOK_PATH, CONSTRUCT_LABELS, CONSTRUCTS, DIMENSIONS, SEED
from gamf.models.maturity_index import aggregate_expert_panel, eigenvector_priorities, judgments_to_matrices, saaty_consistency

CVI_CUT = 0.78
MIN_EXPERTS = 8          # decisions on EH1-EH4
MIN_CONSISTENT = 6       # decisions on EH5-EH7
N_BOOT = 2000
ELIGIBLE_MIN_YEARS = 5
ELIGIBLE_INVOLVEMENT = {"I use GenAI in software teams", "I decide on or lead GenAI adoption", "Both"}

DIMENSION_DESCRIPTIONS = {
    "D1": "A defined GenAI strategy, visible leadership support, budget and alignment with business goals.",
    "D2": "Approved GenAI tools, integrated into development environments and workflows, with a tool-selection process.",
    "D3": "Accessible documentation and organizational knowledge, data quality processes and access controls for GenAI use.",
    "D4": "Training, understanding of GenAI limitations, encouragement to experiment and sharing of good practice.",
    "D5": "Use of GenAI in requirements, design, implementation, testing/debugging, and review/maintenance/deployment.",
    "D6": "Documented usage policies, protection of sensitive information, human review of AI output, risk ownership.",
    "D7": "Measurement of productivity, quality and financial effects of GenAI, and strategy adjustment based on them.",
}

# Level descriptors presented to the expert panel (Part D of the form); experts rate how well each describes its stage.
LEVELS = {
    "L1": ("Exploring", "GenAI use is individual and ad hoc. There is no strategy, no approved tools, no usage policy and "
                        "no measurement; leadership attention is limited."),
    "L2": ("Experimenting", "Some teams run pilots or proofs of concept. Leadership is interested, initial guidelines exist, "
                            "a few tools are tolerated or trialled, and benefits are reported anecdotally."),
    "L3": ("Standardizing", "Approved tools and documented policies apply across the organization. Training is available, "
                            "GenAI is used in several lifecycle phases with defined human review, and first metrics are defined."),
    "L4": ("Scaling", "GenAI is integrated into development environments and pipelines in most teams. Governance roles are "
                      "assigned, internal knowledge is connected to GenAI tools, and productivity and quality effects are measured routinely."),
    "L5": ("Transformative", "GenAI is embedded across the whole software lifecycle. Value, risk and cost are evaluated "
                             "continuously, the strategy is adjusted on evidence, and practices are improved and shared organization-wide."),
}

RELEVANCE = {1: "Not relevant", 2: "Somewhat relevant", 3: "Quite relevant", 4: "Highly relevant"}
CLARITY = {1: "Not clear", 2: "Somewhat clear", 3: "Quite clear", 4: "Very clear"}
FIT = {1: "Does not describe this stage", 2: "Describes it poorly", 3: "Describes it well", 4: "Describes it very well"}
PROFILE_FIELDS = ["expert_code", "consent", "role", "years_experience", "organization_size", "sector", "genai_involvement"]
OVERALL_FIELDS = ["levels_ordered_and_distinct", "missing_dimension", "general_comments", "consent_to_quote"]


def items_table() -> pd.DataFrame:
    cb = pd.read_csv(CODEBOOK_PATH, encoding="utf-8-sig").set_index("Question_ID")
    return pd.DataFrame([{"item": q, "dimension": d, "statement": cb.loc[q, "Question"]} for d in DIMENSIONS for q in CONSTRUCTS[d]])


def pairs() -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(DIMENSIONS) for b in DIMENSIONS[i + 1:]]


# ---------------------------------------------------------------------------------------------------------
# Reading returned workbooks
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Panel:
    profile: pd.DataFrame
    dims: pd.DataFrame
    items: pd.DataFrame
    levels: pd.DataFrame
    overall: pd.DataFrame
    pairwise: pd.DataFrame
    files: pd.DataFrame
    problems: list[str] = field(default_factory=list)


def _kv(x: pd.DataFrame) -> dict:
    return {str(k).strip(): v for k, v in zip(x.iloc[:, 0], x.iloc[:, 1])}


def _int(v, lo: int, hi: int):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return int(f) if f.is_integer() and lo <= f <= hi else np.nan


def read_workbook(path: Path) -> dict:
    sh = pd.read_excel(path, sheet_name=None, dtype=object)
    prof = _kv(sh["A_Profile"])
    code = str(prof.get("expert_code", "")).strip()
    if not code or code == "nan":
        raise ValueError(f"{path.name}: expert_code is empty in A_Profile")
    b, c, d, e = sh["B_Dimensions"], sh["C_Items"], sh["D_Levels"], sh["E_Pairwise"]
    out = {"code": code, "profile": {k: prof.get(k) for k in PROFILE_FIELDS} | {"expert_id": code},
           "overall": {k: _kv(sh["D_Overall"]).get(k) for k in OVERALL_FIELDS} | {"expert_id": code}}
    out["dims"] = pd.DataFrame({"expert_id": code, "dimension": b["code"], "relevance": [_int(v, 1, 4) for v in b["relevance (1-4)"]]})
    out["items"] = pd.DataFrame({"expert_id": code, "item": c["item"], "dimension": c["dimension"],
                                 "relevance": [_int(v, 1, 4) for v in c["relevance (1-4)"]], "clarity": [_int(v, 1, 4) for v in c["clarity (1-4)"]]})
    out["levels"] = pd.DataFrame({"expert_id": code, "level": d["level"], "fit": [_int(v, 1, 4) for v in d["fit (1-4)"]]})
    win = e["more important (A / B / Equal)"].astype(str).str.strip().str.lower()
    out["pairwise"] = pd.DataFrame({"expert_id": code, "dim_a": e["dim_a"], "dim_b": e["dim_b"],
                                    "more_important": np.select([win == "a", win == "b", win == "equal"], [e["dim_a"], e["dim_b"], "equal"], None),
                                    "intensity": e["intensity (1-9)"]})
    return out


def read_panel(folder: Path) -> Panel:
    """Read every returned workbook. A file whose name contains 'revised' supersedes the same expert's original."""
    files = sorted(p for p in Path(folder).glob("*.xlsx") if not p.name.startswith("~$"))
    parsed, log, problems = {}, [], []
    for p in sorted(files, key=lambda q: "revised" in q.name.lower()):  # originals first, revisions override
        try:
            r = read_workbook(p)
        except Exception as exc:  # noqa: BLE001 - report every unreadable file, never guess its content
            problems.append(f"{p.name}: {exc}")
            log.append({"file": p.name, "expert_id": None, "used": False, "reason": str(exc)})
            continue
        if r["code"] in parsed:
            log = [x | {"used": False, "reason": f"superseded by {p.name}"} if x["expert_id"] == r["code"] else x for x in log]
        parsed[r["code"]] = r
        log.append({"file": p.name, "expert_id": r["code"], "used": True, "reason": "revised" if "revised" in p.name.lower() else "original"})
    rs = list(parsed.values())
    cat = lambda k: pd.concat([r[k] for r in rs], ignore_index=True) if rs else pd.DataFrame()  # noqa: E731
    return Panel(profile=pd.DataFrame([r["profile"] for r in rs]), dims=cat("dims"), items=cat("items"), levels=cat("levels"),
                 overall=pd.DataFrame([r["overall"] for r in rs]), pairwise=cat("pairwise"), files=pd.DataFrame(log), problems=problems)


def eligibility(profile: pd.DataFrame) -> pd.DataFrame:
    p = profile.copy()
    yrs = pd.to_numeric(p["years_experience"], errors="coerce")
    p["consented"] = p["consent"].astype(str).str.strip().str.lower().eq("yes")
    p["years_ok"] = yrs >= ELIGIBLE_MIN_YEARS
    p["involvement_ok"] = p["genai_involvement"].astype(str).str.strip().isin(ELIGIBLE_INVOLVEMENT)
    p["eligible"] = p["consented"] & p["years_ok"] & p["involvement_ok"]
    return p


# ---------------------------------------------------------------------------------------------------------
# Content validity
# ---------------------------------------------------------------------------------------------------------
def cvi(df: pd.DataFrame, key: str, rating: str) -> pd.DataFrame:
    rows = []
    for k, g in df.dropna(subset=[rating]).groupby(key, sort=False):
        n, a = len(g), int((g[rating] >= 3).sum())
        icvi = a / n
        pc = comb(n, a) * 0.5**n
        rows.append({key: k, "n_experts": n, "n_rating_3_4": a, "I_CVI": icvi, "kappa_star": (icvi - pc) / (1 - pc),
                     "decision": "retain" if icvi >= CVI_CUT else ("revise" if icvi >= 0.70 else "candidate for removal")})
    return pd.DataFrame(rows)


def s_cvi(table: pd.DataFrame) -> tuple[float, float]:
    return float(table["I_CVI"].mean()), float((table["I_CVI"] == 1.0).mean())


# ---------------------------------------------------------------------------------------------------------
# Fuzzy AHP
# ---------------------------------------------------------------------------------------------------------
def expert_matrices(pairwise: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[str]]:
    mats, problems = {}, []
    for eid, g in pairwise.groupby("expert_id"):
        try:
            mats.update(judgments_to_matrices(g, dimension_codes=DIMENSIONS))
        except ValueError as exc:
            problems.append(str(exc))
    return mats, problems


def inconsistent_pairs(mat: np.ndarray, k: int = 3) -> pd.DataFrame:
    """Pairs whose judgment deviates most from the expert's own priority vector (for the revision request)."""
    w = eigenvector_priorities(mat)
    rows = [{"dim_a": a, "dim_b": b, "given_ratio": mat[i, j], "ratio_implied_by_other_answers": w[i] / w[j],
             "log_deviation": abs(np.log(mat[i, j]) - np.log(w[i] / w[j]))}
            for i, a in enumerate(DIMENSIONS) for j, b in enumerate(DIMENSIONS) if i < j]
    return pd.DataFrame(rows).nlargest(k, "log_deviation")


def weights(mats: dict[str, np.ndarray]) -> np.ndarray:
    return aggregate_expert_panel(mats, DIMENSIONS, cr_threshold=np.inf, exclude_inconsistent=False).ahp.weights


def ahp_analysis(mats: dict[str, np.ndarray], rng: np.random.Generator) -> dict:
    cons = {e: saaty_consistency(m)[2] for e, m in mats.items()}
    ok = {e: m for e, m in mats.items() if cons[e] < 0.10}
    res = {"cr": cons, "consistent": sorted(ok)}
    if not ok:
        return res
    agg = aggregate_expert_panel(ok, DIMENSIONS, cr_threshold=np.inf, exclude_inconsistent=False)
    res["agg_cr"] = saaty_consistency(agg.aggregated_tfn[:, :, 1])[2]
    res["w"] = agg.ahp.weights
    res["fuzzy_w"] = agg.ahp.fuzzy_weights
    res["kendall"] = (agg.kendall_w, agg.kendall_chi2, agg.kendall_p)
    ids = list(ok)
    boots = np.array([weights({f"b{i}": ok[ids[j]] for i, j in enumerate(rng.integers(0, len(ids), len(ids)))}) for _ in range(N_BOOT)])
    res["ci"] = np.percentile(boots, [2.5, 97.5], axis=0)
    loo = np.array([weights({e: m for e, m in ok.items() if e != drop}) for drop in ids]) if len(ids) > 2 else np.empty((0, 7))
    res["loo"] = loo
    res["w_all"] = weights(mats)
    res["w_crisp"] = eigenvector_priorities(np.exp(np.mean([np.log(m) for m in ok.values()], axis=0)))
    return res


def weights_table(res: dict) -> pd.DataFrame:
    w = res["w"]
    t = pd.DataFrame({"dimension": DIMENSIONS, "label": [CONSTRUCT_LABELS[d] for d in DIMENSIONS], "fuzzy_ahp_weight": w,
                      "ci_low": res["ci"][0], "ci_high": res["ci"][1], "fuzzy_l": res["fuzzy_w"][:, 0], "fuzzy_m": res["fuzzy_w"][:, 1],
                      "fuzzy_u": res["fuzzy_w"][:, 2], "rank": pd.Series(w).rank(ascending=False).to_numpy(),
                      "ci_excludes_equal_weight": (res["ci"][0] > 1 / 7) | (res["ci"][1] < 1 / 7),
                      "weight_incl_inconsistent": res["w_all"], "weight_crisp_ahp": res["w_crisp"]})
    if len(res["loo"]):
        t["loo_min"], t["loo_max"] = res["loo"].min(0), res["loo"].max(0)
        ranks = np.vstack([pd.Series(r).rank(ascending=False).to_numpy() for r in res["loo"]])
        t["loo_rank_min"], t["loo_rank_max"] = ranks.min(0), ranks.max(0)
    return t


def seed_rng() -> np.random.Generator:
    return np.random.default_rng(SEED)
