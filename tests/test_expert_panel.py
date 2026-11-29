"""Software test of the expert-panel reader and analysis.

SYNTHETIC TEST FIXTURES ONLY: blank forms are filled with made-up answers inside a temporary folder to check
that the code parses, validates and computes correctly. Nothing is written to outputs/ and none of these
numbers are findings.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from gamf.analysis.common import ROOT
from gamf.analysis.expert import DIMENSIONS, ahp_analysis, cvi, eligibility, expert_matrices, read_panel, seed_rng

FORM = ROOT / "instruments" / "expert_panel" / "GAMF_Expert_Panel_Form.xlsx"


@pytest.fixture(scope="module", autouse=True)
def blank_form():
    spec = importlib.util.spec_from_file_location("mk", ROOT / "src" / "20_make_expert_form.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def fill(path: Path, code: str, priorities: np.ndarray, rating: int, years: int = 10, noise: bool = False) -> None:
    wb = load_workbook(FORM)
    a = wb["A_Profile"]
    for r, v in zip(range(2, 9), [code, "Yes", "Architect", years, "201-500", "IT services", "Both"]):
        a.cell(r, 2, v)
    for sh, cols in (("B_Dimensions", [4]), ("C_Items", [4, 5]), ("D_Levels", [4])):
        ws = wb[sh]
        for r in range(2, ws.max_row + 1):
            for c in cols:
                ws.cell(r, c, rating)
    wb["D_Overall"].cell(2, 2, "Yes")
    e = wb["E_Pairwise"]
    rng = np.random.default_rng(0)
    for r in range(2, 23):
        i, j = DIMENSIONS.index(e.cell(r, 2).value), DIMENSIONS.index(e.cell(r, 4).value)
        ratio = priorities[i] / priorities[j]
        if noise:
            ratio = float(rng.choice([1 / 9, 9]))
        k = int(np.clip(round(max(ratio, 1 / ratio)), 1, 9))
        e.cell(r, 6, "Equal" if k == 1 else ("A" if ratio > 1 else "B"))
        e.cell(r, 7, k)
    wb.save(path)


def test_panel_pipeline(tmp_path):
    pri = np.array([4, 3, 2, 2, 5, 4, 1], float)  # SYNTHETIC
    fill(tmp_path / "E01.xlsx", "E01", pri, 4)
    fill(tmp_path / "E02.xlsx", "E02", pri * np.array([1, 1, 1, 1, 1.2, 1, 1]), 3)
    fill(tmp_path / "E03.xlsx", "E03", pri, 2, years=2)              # ineligible: < 5 years
    fill(tmp_path / "E04.xlsx", "E04", pri, 4, noise=True)            # inconsistent original
    fill(tmp_path / "E04_revised.xlsx", "E04", pri, 4)                # revision supersedes it
    panel = read_panel(tmp_path)
    assert not panel.problems
    assert sorted(panel.profile["expert_id"]) == ["E01", "E02", "E03", "E04"]
    assert panel.files.loc[panel.files["file"] == "E04.xlsx", "used"].item() is False
    prof = eligibility(panel.profile)
    assert prof.set_index("expert_id")["eligible"].to_dict() == {"E01": True, "E02": True, "E03": False, "E04": True}
    ok = set(prof.loc[prof["eligible"], "expert_id"])
    t = cvi(panel.dims[panel.dims["expert_id"].isin(ok)], "dimension", "relevance")
    assert len(t) == 7 and (t["I_CVI"] == 1.0).all()
    mats, probs = expert_matrices(panel.pairwise[panel.pairwise["expert_id"].isin(ok)])
    assert not probs and len(mats) == 3
    res = ahp_analysis(mats, seed_rng())
    assert all(cr < 0.10 for cr in res["cr"].values())
    assert np.isclose(res["w"].sum(), 1) and DIMENSIONS[int(np.argmax(res["w"]))] == "D5"
    assert (res["ci"][0] <= res["w"] + 1e-9).all() and (res["w"] <= res["ci"][1] + 1e-9).all()


def test_cvi_kappa():
    import pandas as pd
    df = pd.DataFrame({"k": ["x"] * 10, "r": [4] * 8 + [2] * 2})  # SYNTHETIC
    t = cvi(df, "k", "r").iloc[0]
    assert t["I_CVI"] == 0.8 and t["decision"] == "retain" and 0.7 < t["kappa_star"] < 0.8
