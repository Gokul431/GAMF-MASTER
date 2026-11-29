"""Build the blank GAMF expert-panel instrument (Amendment 3): one Excel workbook per expert + a readable version.

Outputs (blank forms only, no responses):
  instruments/expert_panel/GAMF_Expert_Panel_Form.xlsx         copy once per expert, set expert_code, send
  instruments/expert_panel/GAMF_Expert_Panel_Questionnaire.md  same content as text (for an online form or a PDF)
"""

from __future__ import annotations

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from gamf.analysis.common import CONSTRUCT_LABELS, DIMENSIONS, ROOT
from gamf.analysis.expert import (CLARITY, DIMENSION_DESCRIPTIONS, ELIGIBLE_INVOLVEMENT, FIT, LEVELS, RELEVANCE, items_table, pairs)

OUT = ROOT / "instruments" / "expert_panel"
SAATY = "1 = equally important; 3 = moderately more; 5 = strongly more; 7 = very strongly more; 9 = extremely more; 2, 4, 6, 8 = in between"
INTRO = [
    "GAMF Expert Panel - Generative AI Adoption Maturity Framework for software organizations",
    "",
    "Thank you for taking part. This study asks experienced software practitioners to judge a proposed framework for "
    "assessing how mature a software organization is in adopting Generative AI (GenAI). It takes about 25-30 minutes.",
    "",
    "Your answers are used only for academic research. You are identified only by an expert code (E01, E02, ...); "
    "no names or company names are recorded or published. Participation is voluntary and you may withdraw at any time "
    "before the analysis by contacting the researcher.",
    "",
    "Please fill in every yellow cell. Sheets: A Profile; B Dimensions; C Items; D Levels and D Overall; E Pairwise; "
    "save the file and return it to the researcher.",
    "",
    "The framework has 7 dimensions (D1-D7), 30 assessment items and 5 maturity levels (L1 Exploring to L5 Transformative).",
]
YELLOW = PatternFill("solid", fgColor="FFF2CC")
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")


def sheet(wb, title, header, rows, widths, answer_cols, validations=()):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = BOLD
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
            if c.column in answer_cols:
                c.fill = YELLOW
    for formula, col, prompt in validations:
        dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True, promptTitle="Answer", prompt=prompt)
        ws.add_data_validation(dv)
        L = ws.cell(1, col).column_letter
        dv.add(f"{L}2:{L}{ws.max_row}")
    ws.freeze_panes = "A2"
    return ws


def main() -> None:
    OUT.mkdir(exist_ok=True)
    items = items_table()
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    for line in INTRO:
        ws.append([line])
    ws.column_dimensions["A"].width = 120
    for row in ws.iter_rows():
        row[0].alignment = WRAP
    ws["A1"].font = Font(bold=True, size=13)

    sizes = "1-50,51-200,201-500,501-1000,1001-5000,More than 5000"
    sheet(wb, "A_Profile", ["field", "answer", "help"], [
        ["expert_code", None, "Filled in by the researcher (E01, E02, ...)"],
        ["consent", None, "I have read the information and agree to take part (Yes / No)"],
        ["role", None, "Your current job role"],
        ["years_experience", None, "Years of professional software-industry experience (number)"],
        ["organization_size", None, "Employees in your organization"],
        ["sector", None, "e.g. IT services / consulting, software product, finance, other"],
        ["genai_involvement", None, "Your involvement with GenAI in software teams"],
    ], [20, 40, 70], {2})
    a = wb["A_Profile"]
    for formula, cell in (('"Yes,No"', "B3"), (f'"{sizes}"', "B6"), ('"' + ",".join(sorted(ELIGIBLE_INVOLVEMENT)) + ',Neither"', "B8")):
        dv = DataValidation(type="list", formula1=formula, allow_blank=True)
        a.add_data_validation(dv)
        dv.add(cell)

    rel = '"1,2,3,4"'
    sheet(wb, "B_Dimensions", ["code", "dimension", "description", "relevance (1-4)"],
          [[d, CONSTRUCT_LABELS[d], DIMENSION_DESCRIPTIONS[d], None] for d in DIMENSIONS], [8, 32, 80, 16], {4},
          [(rel, 4, "How relevant is this dimension to GenAI adoption maturity in software organizations? " + "; ".join(f"{k} = {v}" for k, v in RELEVANCE.items()))])
    sheet(wb, "C_Items", ["item", "dimension", "statement", "relevance (1-4)", "clarity (1-4)", "comment (optional)"],
          [[r.item, f"{r.dimension} {CONSTRUCT_LABELS[r.dimension]}", r.statement, None, None, None] for r in items.itertuples()],
          [7, 30, 70, 15, 13, 40], {4, 5, 6},
          [(rel, 4, "Relevance of the item to its dimension: " + "; ".join(f"{k} = {v}" for k, v in RELEVANCE.items())),
           (rel, 5, "Clarity of the wording: " + "; ".join(f"{k} = {v}" for k, v in CLARITY.items()))])
    sheet(wb, "D_Levels", ["level", "name", "descriptor", "fit (1-4)"],
          [[k, n, d, None] for k, (n, d) in LEVELS.items()], [7, 16, 90, 10], {4},
          [(rel, 4, "How well does the text describe an organization at this stage? " + "; ".join(f"{k} = {v}" for k, v in FIT.items()))])
    sheet(wb, "D_Overall", ["field", "answer", "question"], [
        ["levels_ordered_and_distinct", None, "Are the five levels correctly ordered and clearly distinct? (Yes / No)"],
        ["missing_dimension", None, "Is any important dimension or aspect missing from the framework? If yes, which?"],
        ["general_comments", None, "Any other comments on the framework (optional)"],
        ["consent_to_quote", None, "May your anonymous comments be quoted in the thesis? (Yes / No)"],
    ], [28, 50, 70], {2})
    o = wb["D_Overall"]
    for cell in ("B2", "B5"):
        dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
        o.add_data_validation(dv)
        dv.add(cell)
    sheet(wb, "E_Pairwise", ["pair", "dim_a", "A", "dim_b", "B", "more important (A / B / Equal)", "intensity (1-9)"],
          [[i, x, CONSTRUCT_LABELS[x], y, CONSTRUCT_LABELS[y], None, None] for i, (x, y) in enumerate(pairs(), 1)],
          [6, 7, 32, 7, 32, 18, 14], {6, 7},
          [('"A,B,Equal"', 6, "Which dimension is more important for an organization's GenAI adoption maturity?"),
           ('"1,2,3,4,5,6,7,8,9"', 7, SAATY)])
    e = wb["E_Pairwise"]
    e.cell(e.max_row + 2, 1, "Scale: " + SAATY + ". If you choose Equal, enter 1. Please keep your answers consistent: if A > B and B > C, then A should be > C.")
    wb.save(OUT / "GAMF_Expert_Panel_Form.xlsx")

    md = ["# GAMF Expert Panel Questionnaire", "", *[l for l in INTRO[2:] if l and not l.startswith("Please fill")], "",
          "## Part A - Profile", "", "- Consent: I have read the information above and agree to take part (Yes / No)",
          "- Current job role", "- Years of professional software-industry experience", f"- Organization size ({sizes.replace(',', ' / ')})",
          "- Sector (IT services / consulting, software product, finance, other)",
          "- Involvement with GenAI in software teams (" + " / ".join(sorted(ELIGIBLE_INVOLVEMENT)) + " / Neither)", "",
          "## Part B - Relevance of the seven dimensions", "", "Scale: " + "; ".join(f"{k} = {v}" for k, v in RELEVANCE.items()), "",
          "| Code | Dimension | Description | Relevance (1-4) |", "|---|---|---|---|",
          *[f"| {d} | {CONSTRUCT_LABELS[d]} | {DIMENSION_DESCRIPTIONS[d]} | |" for d in DIMENSIONS], "",
          "## Part C - Items", "", "Relevance of the item to its dimension (1-4, as above) and clarity: " + "; ".join(f"{k} = {v}" for k, v in CLARITY.items()), "",
          "| Item | Dimension | Statement | Relevance | Clarity |", "|---|---|---|---|---|",
          *[f"| {r.item} | {r.dimension} | {r.statement} | | |" for r in items.itertuples()], "",
          "## Part D - Maturity levels", "", "How well does each text describe an organization at that stage? " + "; ".join(f"{k} = {v}" for k, v in FIT.items()), "",
          "| Level | Name | Descriptor | Fit (1-4) |", "|---|---|---|---|", *[f"| {k} | {n} | {d} | |" for k, (n, d) in LEVELS.items()], "",
          "- Are the five levels correctly ordered and clearly distinct? (Yes / No)", "- Is any important dimension or aspect missing? If yes, which?",
          "- Other comments (optional)", "- May your anonymous comments be quoted in the thesis? (Yes / No)", "",
          "## Part E - Pairwise importance of the dimensions", "", "For each pair, choose which dimension is more important for an organization's "
          "GenAI adoption maturity (A, B or Equal) and how much more important. Scale: " + SAATY + ".", "",
          "| # | A | B | More important (A / B / Equal) | Intensity (1-9) |", "|---|---|---|---|---|",
          *[f"| {i} | {x} {CONSTRUCT_LABELS[x]} | {y} {CONSTRUCT_LABELS[y]} | | |" for i, (x, y) in enumerate(pairs(), 1)], ""]
    (OUT / "GAMF_Expert_Panel_Questionnaire.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT / "GAMF_Expert_Panel_Form.xlsx", "and", OUT / "GAMF_Expert_Panel_Questionnaire.md")


if __name__ == "__main__":
    main()
