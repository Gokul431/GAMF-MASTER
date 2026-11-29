"""Thesis figures for Chapter 4 (RO1-RO5), built only from the result files in outputs/results/.

Writes outputs/figures/Fig4_XX_*.png (300 dpi) and .pdf (vector), plus outputs/figures/README.md with captions.
Palette: validated categorical slots 1-4 (blue, orange, aqua, yellow), status colors only for hypothesis
decisions (always with an icon and a text label), one-hue blue ramp for magnitudes.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from gamf.analysis.common import FIGURES_DIR, RESULTS_DIR  # noqa: E402

OUT = FIGURES_DIR
SURF, INK, INK2, MUTED, GRID, AXIS, WASH = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # categorical slots 1-4 (validated, adjacent pairs)
MARK = ["o", "s", "^", "D"]                               # secondary encoding for line series
BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
        "#184f95", "#104281", "#0d366b"]
STATUS = {"supported": ("#0ca30c", "#ffffff", "✓", "Supported"),
          "partially supported": ("#fab219", "#0b0b0b", "◐", "Partially supported"),
          "not supported": ("#d03b3b", "#ffffff", "✕", "Not supported")}
SRC25 = "Source: Stack Overflow Developer Survey 2025 (ODbL v1.0), professional developers."
SRC_ALL = "Source: Stack Overflow Developer Survey 2023, 2024 and 2025 (ODbL v1.0), professional developers."
CAPTIONS: list[tuple[str, str]] = []

ITEM = {"IMP1": "Accelerated my learning", "IMP2": "Automated repetitive tasks", "IMP3": "Solve complex problems",
        "IMP4": "Improved team collaboration", "IMP5": "Improved code quality", "IMP6": "Increased my productivity",
        "IMP7": "Reduced time on tasks", "BAR1": "Accuracy concerns", "BAR2": "Security and privacy concerns",
        "BAR3": "Hard to integrate", "BAR4": "Time and effort to learn", "BAR5": "InfoSec rules forbid use", "BAR6": "Cost of platforms"}
VAR = {"LearnCodeAI": "Learning to code with AI", "Age": "Age", "DevType": "Developer role", "YearsCode": "Years coding",
       "WorkExp": "Years of work experience", "OrgSize": "Organization size", "Industry": "Industry", "RemoteWork": "Remote work",
       "EdLevel": "Education level", "ICorPM": "Individual contributor vs manager"}
PROFILE = {1: "Non-users", 2: "Chat-only users", 3: "Occasional agent users", 4: "Intensive users"}


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name)


def setup() -> None:
    plt.rcParams.update({
        "font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.major.size": 0,
        "ytick.major.size": 0, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": SURF,
        "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False, "legend.fontsize": 8.5, "pdf.fonttype": 42,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def frame(w: float, h: float, top: float = 0.95, bottom: float = 0.80):
    fig = plt.figure(figsize=(w, h))
    return fig, (1 - top / h, bottom / h)


def header(fig, title: str, sub: str) -> None:
    h, w = fig.get_figheight(), fig.get_figwidth()
    assert len(sub) <= w * 15.5, f"subtitle too long for {w}in: {sub}"
    fig.text(0.02, 1 - 0.22 / h, title, fontsize=12.5, fontweight="semibold", color=INK, va="top")
    fig.text(0.02, 1 - 0.50 / h, sub, fontsize=9.5, color=INK2, va="top")


def footer(fig, note: str) -> None:
    import textwrap
    width = int(fig.get_figwidth() * 18.5)
    fig.text(0.02, 0.08 / fig.get_figheight(), "\n".join(textwrap.wrap(note, width)), fontsize=7.5, color=MUTED, va="bottom", linespacing=1.4)


def clean(ax, grid: str | None = "x") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=9.5, fontweight="semibold", color=INK, pad=8)


def save(fig, stem: str, caption: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)
    CAPTIONS.append((stem, caption))


def f3(x: float) -> str:
    s = f"{x:.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def fmt_ci(e, lo, hi, d=2) -> str:
    q = lambda v: f"{v:.{d}f}".replace("-", "−")  # noqa: E731
    return f"{q(e)} [{q(lo)}, {q(hi)}]"


# ------------------------------------------------------------------------------------------------------------------
def fig01_samples() -> None:
    log = {t["test"]: t for t in json.loads((RESULTS_DIR / "test_log.json").read_text())["tests"]}
    flow = rd("SO2025_O5_sample_flow.csv").set_index("stage")["n"]
    rows = [("All 2025 respondents", int(flow.iloc[0]), 0), ("Professional developers", int(flow.iloc[1]), 0),
            ("RO5  trust–use gap model", int(flow.iloc[2]), 1),
            ("RO2  adoption profiles", int(log["Sample (all 5 indicators)"]["estimate"]), 1),
            ("RO4  services vs product", int(log["Hedges g, services vs balanced product: USE"]["n"]), 1),
            ("RO1  scale validation", int(log["Sample (all 13 items answered)"]["estimate"]), 1),
            ("RO3  PLS-SEM model", int(log["a: ADOPT->IMPACT (5,000 bootstrap)"]["n"]), 1)]
    pro = rows[1][1]
    fig, (t, b) = frame(6.5, 3.9, top=1.2)
    ax = fig.add_axes([0.30, b, 0.62, t - b])
    y = np.arange(len(rows))[::-1]
    for yi, (lab, n, kind) in zip(y, rows):
        ax.barh(yi, n, height=0.55, color=C[0] if kind else BLUE[3], zorder=2)
        txt = f"{n:,}" + (f"  ({n / pro:.0%} of professionals)" if kind else "")
        ax.text(n + 600, yi, txt, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 62000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0"))
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE[3]), plt.Rectangle((0, 0), 1, 1, color=C[0])],
              labels=["Survey base", "Analysis sample"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    header(fig, "Analysis samples drawn from the 2025 survey", "Each objective uses the professional developers who answered every item it needs")
    footer(fig, SRC25 + " RO5 trend also uses 2023 (n = 46,859) and 2024 (n = 28,087). RO4 shows the AI-use comparison.")
    save(fig, "Fig4_01_sample_flow", "Sample sizes for each research objective, from all 2025 respondents to the analysis samples.")


def fig02_scoreboard() -> None:
    tab = rd("results_table.csv")
    hyp = tab[tab["hypothesis"] != "(objective)"].reset_index(drop=True)
    rel = rd("SO2025_RO1_reliability.csv").set_index("scale")
    cfa = rd("SO2025_RO1_cfa_fit.csv").iloc[0]
    inv = rd("SO2025_RO1_invariance.csv").set_index("level")
    stab = rd("SO2023-25_RO5_H5d_stability.csv")
    efa = rd("SO2025_RO1_efa_loadings.csv")
    r = hyp.set_index("hypothesis")
    q = lambda v, d=2: f"{v:.{d}f}".replace("0.", ".", 1).replace("-", "−")  # noqa: E731
    key = {  # enough decimals that a value just below/above a cut-off never rounds onto it
        "H1a": f"{int(efa['meets_rule'].sum())} of 13 items meet the loading rule",
        "H1b": f"CFI {q(cfa.CFI, 3)}, TLI {q(cfa.TLI, 3)}, RMSEA {q(cfa.RMSEA, 4)}",
        "H1c": f"CR Impact {q(rel.loc['IMPACT', 'CR'])}, Barrier {q(rel.loc['BARRIER', 'CR'])}",
        "H1d": f"AVE Impact {q(rel.loc['IMPACT', 'AVE'], 3)}, Barrier {q(rel.loc['BARRIER', 'AVE'])}",
        "H1e": f"HTMT {q(r.loc['H1e', 'estimate'])}",
        "H1f": f"ΔCFI metric {q(inv.loc['metric', 'delta_CFI'], 4)}, scalar {q(inv.loc['scalar', 'delta_CFI'], 4)}",
        "H2": f"Rule selected K = {int(r.loc['H2', 'estimate'])}",
        "H5d": "ρ = " + ", ".join(f"{q(x)} ({c[:4]} vs 2025)" for x, c in zip(stab["spearman_rho"], stab["comparison"])),
    }
    sym = {"H3": ("β", 3), "H4": ("g", 2), "H5a": ("R²", 3), "H5b": ("ΔR²", 3), "H5c": ("ρ", 2)}
    for h in r.index:
        if h not in key:
            s, d = sym.get(h, sym.get(h[:2]))
            key[h] = f"{s} = {fmt_ci(r.loc[h, 'estimate'], r.loc[h, 'ci_low'], r.loc[h, 'ci_high'], d)}"
    hyp["description"] = hyp["description"].str.replace("->", "→")
    n = len(hyp)
    rowh = 0.27
    fig, (t, b) = frame(7.8, 1.35 + n * rowh + 0.45, top=1.05, bottom=0.45)
    ax = fig.add_axes([0.02, b, 0.96, t - b])
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.5, -1.2)
    ax.axis("off")
    cols = {"obj": 0.0, "h": 0.06, "desc": 0.115, "key": 0.50, "pill": 0.815}
    for k, lab in (("obj", "RO"), ("h", "Hyp."), ("desc", "Hypothesis"), ("key", "Key result"), ("pill", "Decision")):
        ax.text(cols[k], -0.9, lab, fontsize=8.5, color=MUTED, fontweight="semibold", va="center")
    ax.plot([0, 1], [-0.55, -0.55], color=AXIS, lw=0.8)
    prev = None
    for i, row in hyp.iterrows():
        if row.objective != prev and prev is not None:
            ax.plot([0, 1], [i - 0.5, i - 0.5], color=GRID, lw=0.8)
        if row.objective != prev:
            ax.text(cols["obj"], i, row.objective, fontsize=9, fontweight="semibold", color=INK, va="center")
        prev = row.objective
        ax.text(cols["h"], i, row.hypothesis, fontsize=8.5, color=INK, va="center")
        ax.text(cols["desc"], i, row.description, fontsize=8.5, color=INK, va="center")
        ax.text(cols["key"], i, key[row.hypothesis], fontsize=8.2, color=INK2, va="center")
        fill, txt, icon, label = STATUS[row.status]
        ax.add_patch(FancyBboxPatch((cols["pill"], i - 0.32), 0.175, 0.64, boxstyle="round,pad=0,rounding_size=0.012",
                                    mutation_aspect=8, facecolor=fill, edgecolor="none"))
        ax.text(cols["pill"] + 0.012, i, icon, fontsize=8.5, color=txt, va="center", fontfamily="Segoe UI Symbol")
        ax.text(cols["pill"] + 0.038, i, label, fontsize=8, color=txt, va="center", fontweight="semibold")
    cnt = hyp["status"].value_counts()
    header(fig, f"{n} pre-registered hypotheses: {cnt.get('supported', 0)} supported, {cnt.get('partially supported', 0)} partially, "
                f"{cnt.get('not supported', 0)} not supported",
           "Every hypothesis is reported with its pre-specified decision rule, including those that failed")
    footer(fig, SRC_ALL + " Intervals are 95% bootstrap CIs. Decision rules: analysis_plan.md, Amendment 2.")
    save(fig, "Fig4_02_hypothesis_scoreboard", "Decision for every pre-registered hypothesis (H1a-H5d) with its key estimate.")


def fig03_efa() -> None:
    e = rd("SO2025_RO1_efa_loadings.csv")
    m = np.array([[r.loading, r.cross_loading] if r.scale == "IMPACT" else [r.cross_loading, r.loading] for r in e.itertuples()])
    labels = [f"{r.item}  {ITEM[r.item]}" for r in e.itertuples()]
    fig, (t, b) = frame(6.5, 5.4, top=1.35)
    ax = fig.add_axes([0.36, b, 0.30, t - b])
    cmap = LinearSegmentedColormap.from_list("blue", [SURF] + BLUE[:: 2] + [BLUE[-1]])
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=0.9, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(2):
            ax.text(j, i, f3(m[i, j]), ha="center", va="center", fontsize=8.5, color="#ffffff" if m[i, j] > 0.5 else INK)
    ax.set_xticks([0, 1], ["Impact\nfactor", "Barrier\nfactor"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    for x in (0.5,):
        ax.axvline(x, color=SURF, lw=2)
    for y in np.arange(0.5, len(labels) - 1, 1):
        ax.axhline(y, color=SURF, lw=2)
    ax.axhline(6.5, color=SURF, lw=6)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, r in enumerate(e.itertuples()):
        if not r.meets_rule:
            ax.text(1.62, i, "below .40", va="center", fontsize=8, color=INK2)
            ax.plot([1.53], [i], marker="o", ms=5, color=STATUS["not supported"][0], clip_on=False)
    cax = fig.add_axes([0.86, b + 0.05, 0.022, (t - b) * 0.6])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.3, 0.6, 0.9])
    cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["0", ".30", ".60", ".90"], fontsize=7.5, color=INK2)
    cb.ax.set_title("Loading", fontsize=8, color=INK2, loc="left")
    header(fig, "Impact items load strongly; two barrier items fall below the .40 rule",
           "Two-factor EFA (minres, oblimin). Rule: own loading ≥ .40, cross-loading < .30")
    footer(fig, SRC25 + " n = 4,693 (random half of the 9,387 respondents with all 13 items). Parallel analysis suggested 3 factors.")
    save(fig, "Fig4_03_efa_loadings", "EFA loadings of the 7 AI Impact and 6 AI Barrier items on the two factors (RO1, H1a).")


def fig04_reliability() -> None:
    rel = rd("SO2025_RO1_reliability.csv").set_index("scale")
    htmt = rd("SO2025_RO1_htmt.csv")
    hv = float(htmt.select_dtypes("number").iloc[0, 0]) if len(htmt) else np.nan
    rows = [("Cronbach's α", "alpha", 0.70, "≥ .70"), ("Composite reliability", "CR", 0.70, "> .70"), ("Average variance extracted", "AVE", 0.50, "> .50")]
    fig, (t, b) = frame(6.5, 3.6, top=1.2)
    ax = fig.add_axes([0.30, b, 0.64, t - b])
    ys = np.arange(len(rows) + 1)[::-1]
    for y, (lab, col, thr, tl) in zip(ys, rows):
        ax.axvspan(0, thr, ymin=0, ymax=1, color="none")
        ax.add_patch(plt.Rectangle((0, y - 0.32), thr, 0.64, color=WASH, zorder=1, lw=0))
        ax.plot([thr, thr], [y - 0.32, y + 0.32], color=INK2, lw=1, zorder=2)
        ax.text(thr, y + 0.40, tl, ha="center", fontsize=7.5, color=INK2)
        for k, (sc, c, mk) in enumerate((("IMPACT", C[0], "o"), ("BARRIER", C[1], "s"))):
            v = rel.loc[sc, col]
            ax.plot(v, y, marker=mk, ms=9, color=c, mec=SURF, mew=2, zorder=4)
            ax.text(v + (0.022 if sc == "IMPACT" else -0.022), y, f3(v), ha="left" if sc == "IMPACT" else "right", va="center",
                    fontsize=8, color=INK, zorder=5)
    y = ys[-1]
    ax.add_patch(plt.Rectangle((0.85, y - 0.32), 0.15, 0.64, color=WASH, zorder=1, lw=0))
    ax.plot([0.85, 0.85], [y - 0.32, y + 0.32], color=INK2, lw=1, zorder=2)
    ax.text(0.85, y + 0.40, "< .85", ha="center", fontsize=7.5, color=INK2)
    ax.plot(hv, y, marker="D", ms=8, color=INK2, mec=SURF, mew=2, zorder=4)
    ax.text(hv + 0.022, y, f3(hv), ha="left", va="center", fontsize=8, color=INK)
    ax.set_yticks(ys, [r[0] for r in rows] + ["HTMT, Impact vs Barrier"])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.8, len(rows) + 0.7)
    ax.set_xticks([0, .2, .4, .6, .8, 1], ["0", ".2", ".4", ".6", ".8", "1"])
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C[0], ms=8), Line2D([], [], marker="s", ls="", color=C[1], ms=8),
                       Line2D([], [], marker="D", ls="", color=INK2, ms=7), plt.Rectangle((0, 0), 1, 1, color=WASH)],
              labels=["AI Impact scale", "AI Barrier scale", "Between scales", "Fails the threshold"], loc="upper center",
              bbox_to_anchor=(0.45, 1.13), ncol=4, handletextpad=0.4, columnspacing=1.2)
    header(fig, "The Impact scale is reliable and valid; the Barrier scale is not",
           "Reliability and validity against pre-registered thresholds (shaded zone fails)")
    footer(fig, SRC25 + " CFA half, n = 4,694.")
    save(fig, "Fig4_04_reliability_validity", "Reliability (alpha, CR), convergent validity (AVE) and discriminant validity (HTMT) of the two scales (RO1, H1c-H1e).")


def fig05_fit() -> None:
    cfa = rd("SO2025_RO1_cfa_fit.csv").iloc[0]
    inv = rd("SO2025_RO1_invariance.csv").set_index("level")
    fig, (t, b) = frame(7.0, 3.5, top=1.05)
    specs = [("a  Higher is better (≥ .90)", [("CFI", cfa.CFI), ("TLI", cfa.TLI)], 0.90, (0.80, 1.0), True),
             ("b  Lower is better (≤ .08)", [("RMSEA", cfa.RMSEA), ("SRMR", cfa.SRMR)], 0.08, (0.0, 0.12), False)]
    lefts = [0.08, 0.41, 0.74]
    for k, (title, vals, thr, lim, higher) in enumerate(specs):
        ax = fig.add_axes([lefts[k], b, 0.23, t - b - 0.08])
        for y, (lab, v) in enumerate(vals[::-1]):
            ok = v >= thr if higher else v <= thr
            fill, _, icon, _ = STATUS["supported" if ok else "not supported"]
            ax.plot([lim[0], v], [y, y], color=GRID, lw=2, zorder=1)
            ax.plot(v, y, "o", ms=9, color=fill, mec=SURF, mew=2, zorder=3)
            ax.text(v, y + 0.22, f"{f'{v:.4f}'.replace('0.', '.', 1) if abs(v - thr) < 0.005 else f3(v)}  {icon} {'meets' if ok else 'misses'}",
                    ha="center", fontsize=8, color=INK, fontfamily="Segoe UI Symbol")
        ax.axvline(thr, color=INK2, lw=1)
        ax.set_yticks(range(len(vals)), [l for l, _ in vals[::-1]])
        ax.set_xlim(*lim)
        ax.set_ylim(-0.6, len(vals) - 0.3)
        clean(ax)
        ax.spines["left"].set_visible(False)
        panel_label(ax, title)
    ax = fig.add_axes([lefts[2], b, 0.23, t - b - 0.08])
    steps = [("Metric", inv.loc["metric", "delta_CFI"]), ("Scalar", inv.loc["scalar", "delta_CFI"])]
    for y, (lab, v) in enumerate(steps[::-1]):
        ok = v >= -0.010
        fill, _, icon, _ = STATUS["supported" if ok else "not supported"]
        ax.barh(y, v, height=0.40, color=C[0], zorder=2)
        ax.text(-0.0195, y + 0.33, f"{v:.4f}  {icon} {'holds' if ok else 'fails'}".replace("-", "−"), ha="left",
                fontsize=8, color=INK, fontfamily="Segoe UI Symbol")
    ax.axvline(-0.010, color=INK2, lw=1)
    ax.text(-0.0097, -0.52, "−.010 limit", ha="left", fontsize=7.5, color=INK2)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_yticks([0, 1], [s[0] for s in steps[::-1]])
    ax.set_xlim(-0.02, 0.002)
    ax.set_xticks([-0.02, -0.01, 0], ["−.020", "−.010", "0"])
    ax.set_ylim(-0.65, 1.65)
    ax.set_xlabel("ΔCFI vs previous step")
    clean(ax)
    ax.spines["left"].set_visible(False)
    panel_label(ax, "c  Invariance across org size")
    header(fig, "Model fit is borderline, and scale means are not comparable across org sizes",
           "CFA fit indices (a, b); change in CFI when equalizing loadings (metric) and intercepts (scalar) (c)")
    footer(fig, SRC25 + " CFA half n = 4,694; invariance n = 7,722 (small, medium, large organizations).")
    save(fig, "Fig4_05_cfa_fit_invariance", "CFA fit of the two-factor model and measurement invariance across organization size (RO1, H1b, H1f).")


def fig06_model_selection() -> None:
    s = rd("SO2025_RO2_model_sweep.csv")
    models = list(dict.fromkeys(s["model"]))
    fig, (t, b) = frame(7.0, 5.8, top=1.45, bottom=0.95)
    panels = [("bic", "a  BIC (lower is better)", None), ("entropy_r2", "b  Classification entropy R²", 0.80),
              ("stability_ari_mean", "c  Bootstrap stability (mean ARI)", 0.75), ("min_class_prop", "d  Smallest profile (share)", 0.05)]
    gw, gh = 0.40, (t - b - 0.10) / 2
    for k, (col, title, thr) in enumerate(panels):
        ax = fig.add_axes([0.09 + (k % 2) * 0.48, b + (1 - k // 2) * (gh + 0.10), gw, gh])
        for i, mname in enumerate(models):
            d = s[s["model"] == mname]
            ax.plot(d["k"], d[col], color=C[i], lw=2, marker=MARK[i], ms=6, mec=SURF, mew=1.5, zorder=3)
        sel = s[(s["model"] == "GMM (full)") & (s["k"] == 4)].iloc[0]
        ax.plot(4, sel[col], "o", ms=15, mfc="none", mec=INK, mew=1.3, zorder=4)
        if thr is not None:
            ax.axhline(thr, color=INK2, lw=1, zorder=2)
            left = col == "min_class_prop"
            ax.text(1.85 if left else 6.55, thr, f"minimum {thr:.2f}".replace("0.", "."), fontsize=7.5, color=INK2, va="bottom",
                    ha="left" if left else "right")
        ax.set_xticks([2, 3, 4, 5, 6])
        ax.set_xlim(1.8, 6.6)
        if col == "bic":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K".replace("-", "−")))
        clean(ax, "y")
        panel_label(ax, title)
        if k >= 2:
            ax.set_xlabel("Number of profiles (K)")
        if k == 0:
            ax.annotate("Selected: GMM (full), K = 4", (4, sel[col]), (4.4, 160000), fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    fig.legend(handles=[Line2D([], [], color=C[i], lw=2, marker=MARK[i], ms=6) for i in range(len(models))] +
               [Line2D([], [], marker="o", ls="", ms=11, mfc="none", mec=INK)], labels=models + ["Selected solution"],
               loc="upper left", bbox_to_anchor=(0.03, 1 - 0.78 / fig.get_figheight()), ncol=5, handletextpad=0.4, columnspacing=1.0)
    header(fig, "The pre-registered rule selects four profiles, not the hypothesised five",
           "Rule: entropy ≥ .80, stability ≥ .75 and smallest profile ≥ 5%, then lowest BIC. BIC alone would pick K = 6")
    footer(fig, SRC25 + " n = 23,279; 50 bootstrap resamples per solution.")
    save(fig, "Fig4_06_profile_model_selection", "Model comparison for the adoption profiles, K = 2-6, four model families (RO2, H2).")


def fig07_profiles() -> None:
    p = rd("SO2025_RO2_profile_means.csv").set_index("profile")
    ind = [("USE", "AI use", 4), ("SDLC", "SDLC\nshare", 1), ("AGENT", "Agent\nuse", 4),
           ("TRUST", "Trust", 4), ("SENT", "Senti-\nment", 4)]
    short = {1: "Non-users", 2: "Chat-only", 3: "Occasional agent", 4: "Intensive"}
    fig, (t, b) = frame(7.5, 4.6, top=1.45)
    ax = fig.add_axes([0.08, b, 0.40, t - b])
    x = np.arange(len(ind))
    ends = []
    for i, (pid, r) in enumerate(p.iterrows()):
        v = [r[c] / mx for c, _, mx in ind]
        ax.plot(x, v, color=C[i], lw=2, marker=MARK[i], ms=6, mec=SURF, mew=1.5, zorder=3)
        ends.append((v[-1], i, pid, r["share"]))
    ends.sort()
    pos, last = [], -1
    for v, i, pid, sh in ends:
        yv = max(v, last + 0.075)
        pos.append((yv, v, i, pid, sh))
        last = yv
    for yv, v, i, pid, sh in pos:
        ax.plot([x[-1] + 0.10, x[-1] + 0.30], [v, yv], color=AXIS, lw=0.8, clip_on=False)
        ax.text(x[-1] + 0.34, yv, f"{pid} {short[pid]} ({sh:.0%})", va="center", fontsize=8, color=INK, clip_on=False)
    ax.set_xticks(x, [l for _, l, _ in ind], fontsize=8)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(-0.2, len(ind) - 0.8)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Profile mean, % of scale maximum")
    clean(ax, "y")
    ax.spines["bottom"].set_bounds(0, len(ind) - 1)
    panel_label(ax, "a  Indicator profile")
    ax2 = fig.add_axes([0.80, b, 0.17, t - b])
    yy = np.arange(len(p))[::-1]
    for y, (i, (pid, r)) in zip(yy, enumerate(p.iterrows())):
        ax2.barh(y, r["gap"], height=0.5, color=C[i], zorder=2)
        ax2.text(r["gap"] + 0.01, y, f3(r["gap"]), va="center", fontsize=8, color=INK)
    ax2.set_yticks(yy, [f"{pid} {short[pid]}" for pid in p.index], fontsize=8)
    ax2.set_xlim(0, 0.55)
    ax2.set_xticks([0, .2, .4], ["0", ".2", ".4"])
    clean(ax2)
    ax2.spines["left"].set_visible(False)
    panel_label(ax2, "b  Trust–use gap")
    fig.legend(handles=[Line2D([], [], color=C[i], lw=2, marker=MARK[i], ms=6) for i in range(4)],
               labels=[f"{pid} {PROFILE[pid]}" for pid in p.index], loc="upper left", bbox_to_anchor=(0.03, 1 - 0.78 / fig.get_figheight()),
               ncol=4, handletextpad=0.4, columnspacing=1.2)
    js = ", ".join(f"{r['JOBSAT']:.2f}" for _, r in p.iterrows())
    header(fig, "Four adoption profiles: the heaviest users trust AI most but show the widest gap",
           "Profile means of the five clustering indicators (a) and the trust–use gap on a 0–1 scale (b)")
    footer(fig, SRC25 + f" n = 23,279; GMM (full covariance), K = 4. Profile names are interpretive labels. Mean job satisfaction "
                        f"(0–10) by profile 1–4: {js}.")
    save(fig, "Fig4_07_adoption_profiles", "Indicator profiles and trust-use gap of the four developer adoption profiles (RO2).")


def fig08_path() -> None:
    pth = rd("SO2025_RO3_paths.csv").set_index("path")
    fit = rd("SO2025_RO3_r2_q2_srmr.csv").set_index("construct")
    load = rd("SO2025_RO3_outer_loadings.csv")
    g = lambda k: pth.loc[k]  # noqa: E731
    fig = plt.figure(figsize=(7.0, 4.6))
    ax = fig.add_axes([0.01, 0.17, 0.98, 0.68])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fill=BLUE[0], fs=10):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.15", facecolor=fill, edgecolor="none"))
        ax.text(x, y + (0.13 if sub else 0), title, ha="center", va="center", fontsize=fs, fontweight="semibold", color=INK)
        if sub:
            ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=8, color=INK2)

    def arrow(p0, p1, row, label_xy, rad=0.0, ha="center"):
        r = g(row)
        sig = r.ci_low > 0 or r.ci_high < 0
        lw = 1 + 5 * min(abs(r.estimate), 0.65)
        ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_length=6,head_width=4",
                                     lw=lw if sig else 1, color=INK if sig else MUTED, shrinkA=0, shrinkB=0, zorder=2))
        f2 = "" if pd.isna(r.f2) else f"\nf² = {r.f2:.3f}".replace("0.", ".", 1)
        ax.text(*label_xy, f"β = {fmt_ci(r.estimate, r.ci_low, r.ci_high, 3)}{f2}" + ("" if sig else "\nnot significant"),
                ha=ha, va="center", fontsize=8, color=INK if sig else INK2,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none"))

    box(2.6, 3.3, 1.7, 0.95, "Adoption", "USE · SDLC · AGENT")
    box(6.0, 3.3, 1.8, 0.95, "Perceived impact", f"R² = {f3(fit.loc['IMPACT', 'R2'])}")
    box(9.1, 3.3, 1.5, 0.95, "Job satisfaction", f"R² = {f3(fit.loc['JOBSAT', 'R2'])}", fs=9.5)
    box(6.0, 0.7, 1.9, 0.75, "InfoSec restrictions", "single item", fill=WASH, fs=9)
    box(3.4, 0.7, 2.0, 0.75, "Adoption × InfoSec", "interaction term", fill=WASH, fs=9)
    for k, (lab, ly) in enumerate(zip(["USE", "SDLC", "AGENT"], [4.6, 3.3, 2.0])):
        l = load[(load.construct == "ADOPT") & (load.indicator == lab)].loading.iloc[0]
        box(0.45, ly, 0.8, 0.5, lab, fill=WASH, fs=8)
        ax.add_patch(FancyArrowPatch((1.75, 3.3), (0.86, ly), arrowstyle="-|>,head_length=4,head_width=2.5", lw=0.8, color=INK2))
        ax.text(1.30, (3.3 + ly) / 2, f3(l), fontsize=7.5, color=INK2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none"), zorder=3)
    arrow((3.45, 3.3), (5.1, 3.3), "a: ADOPT->IMPACT", (4.27, 3.95))
    arrow((6.9, 3.3), (8.35, 3.3), "b: IMPACT->JOBSAT", (7.62, 2.55))
    arrow((2.8, 3.78), (8.9, 3.78), "c': ADOPT->JOBSAT (direct)", (5.85, 5.35), rad=-0.32)
    arrow((6.0, 1.08), (6.0, 2.82), "INFOSEC->IMPACT", (6.15, 1.95), ha="left")
    arrow((4.4, 0.95), (5.4, 2.82), "ADOPTxINFOSEC->IMPACT (moderation)", (3.95, 1.95), ha="right")
    ind = g("ab: indirect ADOPT->IMPACT->JOBSAT")
    fig.text(0.02, 0.135, f"Indirect effect adoption → impact → job satisfaction: {fmt_ci(ind.estimate, ind.ci_low, ind.ci_high, 3)}.   "
                         f"Q²predict: impact {f3(fit.loc['IMPACT', 'Q2_predict'])}, job satisfaction {f3(fit.loc['JOBSAT', 'Q2_predict'])}.   "
                         f"SRMR = {f3(fit.iloc[0]['SRMR_saturated'])}.", fontsize=8, color=INK2)
    header(fig, "Adoption strongly predicts perceived impact, but barely moves job satisfaction",
           "PLS-SEM structural model. Arrow width scales with β; grey arrows: 95% CI includes 0")
    footer(fig, SRC25 + f" n = {int(pth.iloc[0]['n']):,}; 5,000 bootstrap resamples, 95% percentile CIs. Associations, not causal effects.")
    save(fig, "Fig4_08_pls_sem_paths", "PLS-SEM path model: adoption, perceived impact, job satisfaction and InfoSec moderation (RO3, H3a-H3d).")


def fig09_forest() -> None:
    d = rd("SO2025_RO4_benchmark.csv")
    lab = {"USE": "AI use frequency", "TRUST": "Trust in AI accuracy", "IMP6": "Perceived productivity gain", "SDLC": "Share of SDLC tasks with AI",
           "AGENT": "AI agent use", "gap": "Trust–use gap"}
    hyp = {"USE": "H4a", "TRUST": "H4b", "IMP6": "H4c"}
    fig, (t, b) = frame(7.0, 3.9, top=1.3, bottom=0.95)
    ax = fig.add_axes([0.32, b, 0.30, t - b])
    ys = np.arange(len(d))[::-1]
    ax.axvspan(-0.2, 0.2, color=WASH, zorder=0, lw=0)
    ax.text(-0.19, len(d) - 0.35, "negligible: |g| < 0.2", ha="left", fontsize=7.5, color=INK2,
            bbox=dict(boxstyle="round,pad=0.1", fc=WASH, ec="none"), zorder=2)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    for y, r in zip(ys, d.itertuples()):
        h = r.outcome in hyp
        ax.plot([r.ci_low, r.ci_high], [y, y], color=C[0], lw=2, zorder=2)
        ax.plot(r.hedges_g, y, "o", ms=8, color=C[0] if h else SURF, mec=C[0] if not h else SURF, mew=2 if h else 1.8, zorder=3)
        ax.text(1.06, y, f"{fmt_ci(r.hedges_g, r.ci_low, r.ci_high)}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
        ax.text(1.62, y, f"{r.n_services:,} / {r.n_product:,}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.text(1.06, len(d) - 0.35, "g [95% CI]", transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED, fontweight="semibold")
    ax.text(1.62, len(d) - 0.35, "n services / product", transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED, fontweight="semibold")
    ax.set_yticks(ys, [lab[o] + (f"  ({hyp[o]})" if o in hyp else "") for o in d["outcome"]])
    ax.set_xlim(-0.4, 0.4)
    ax.set_ylim(-0.6, len(d) - 0.1)
    ax.set_xlabel("Hedges' g  (← product higher  |  services higher →)")
    clean(ax, None)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C[0], ms=7), Line2D([], [], marker="o", ls="", mfc=SURF, mec=C[0], ms=7, mew=1.8)],
              labels=["Pre-registered hypothesis", "Descriptive"], loc="upper left", ncol=2,
              bbox_to_anchor=(0.03, 1 - 0.78 / fig.get_figheight()), bbox_transform=fig.transFigure)
    header(fig, "IT-services and product developers do not differ on any outcome",
           "Standardized differences after entropy balancing on role, experience and organization size")
    footer(fig, SRC25 + " Services = 'Computer Systems Design and Services'; product = 'Software Development'. 2,000 bootstrap resamples. Descriptive, not causal.")
    save(fig, "Fig4_09_services_vs_product_forest", "Hedges' g with 95% CIs for IT-services vs product developers after entropy balancing (RO4, H4a-H4c).")


def fig10_drivers() -> None:
    a = rd("SO2025_O5_shap_importance_primary.csv").sort_values("share_of_total")
    c = rd("SO2025_RO5_H5c_driver_agreement.csv").sort_values("importance_product")
    perf = {t["hypothesis"]: t for t in json.loads((RESULTS_DIR / "test_log.json").read_text())["tests"] if t["hypothesis"] in ("H5a", "H5b", "H5c") and t["status"] != "descriptive"}
    fig, (t, b) = frame(7.0, 4.5, top=1.2, bottom=0.95)
    ax = fig.add_axes([0.26, b, 0.20, t - b])
    y = np.arange(len(a))
    ax.barh(y, a["share_of_total"], height=0.55, color=C[0], zorder=2)
    for yi, v in zip(y, a["share_of_total"]):
        ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [VAR[v] for v in a["variable"]], fontsize=8)
    ax.set_xlim(0, 0.52)
    ax.set_xticks([0, .2, .4], ["0", "20%", "40%"])
    clean(ax)
    ax.spines["left"].set_visible(False)
    panel_label(ax, "a  All professionals (share of |SHAP|)")
    ax2 = fig.add_axes([0.73, b, 0.24, t - b])
    y2 = np.arange(len(c))
    for yi, r in zip(y2, c.itertuples()):
        ax2.plot([r.importance_services, r.importance_product], [yi, yi], color=AXIS, lw=1.5, zorder=1)
        ax2.plot(r.importance_services, yi, "s", ms=9, color=C[1], mec=SURF, mew=2, zorder=3)
        ax2.plot(r.importance_product, yi, "o", ms=7, color=C[0], mec=SURF, mew=1.5, zorder=4)  # on top: values can coincide
    ax2.set_yticks(y2, [VAR[v] for v in c["variable"]], fontsize=8)
    ax2.set_xlim(0, 0.11)
    ax2.set_xticks([0, 0.05, 0.10], ["0", ".05", ".10"])
    ax2.set_xlabel("Mean |SHAP|")
    clean(ax2)
    ax2.spines["left"].set_visible(False)
    h5a, h5c = perf["H5a"], perf["H5c"]
    panel_label(ax2, f"b  By group (ρ = {h5c['estimate']:.2f})")
    ax2.legend(handles=[Line2D([], [], marker="o", ls="", color=C[0], ms=7), Line2D([], [], marker="s", ls="", color=C[1], ms=7)],
               labels=["Product", "Services"], loc="center right")
    header(fig, "Learning to code with AI is the dominant driver of the trust–use gap",
           f"LightGBM + SHAP, out-of-fold R² = {fmt_ci(h5a['estimate'], h5a['ci_low'], h5a['ci_high'], 3)}; ridge regression did slightly better")
    footer(fig, SRC25 + " n = 25,690, folds grouped by country (a); services n = 526, product n = 12,804, Industry excluded (b).")
    save(fig, "Fig4_10_gap_drivers_shap", "SHAP importance of trust-use gap predictors overall and by developer group (RO5, H5a-H5c).")


def fig11_trend() -> None:
    ph = rd("SO2023-25_RO5_posthoc_users_only_trust.csv")
    tr = rd("SO2023-25_RO5_H5d_gap_trend.csv")
    fig, (t, b) = frame(7.0, 3.7, top=1.05)
    w = 0.26
    yrs = ph["year"].to_numpy()
    for k in range(3):
        ax = fig.add_axes([0.07 + k * 0.325, b, w, t - b - 0.08])
        if k == 0:
            v = ph["share_professionals_using_AI"].to_numpy()
            ax.plot(yrs, v, color=C[0], lw=2, marker="o", ms=7, mec=SURF, mew=2)
            for x, y in zip(yrs, v):
                ax.text(x, y + 0.045, f"{y:.0%}", ha="center", fontsize=8, color=INK)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
            panel_label(ax, "a  Professionals using AI tools")
        elif k == 1:
            v = ph["mean_trust_users"].to_numpy()
            ax.fill_between(yrs, ph["ci_low"], ph["ci_high"], color=C[0], alpha=0.10, lw=0)
            ax.plot(yrs, v, color=C[0], lw=2, marker="o", ms=7, mec=SURF, mew=2)
            for x, y in zip(yrs, v):
                ax.text(x, y + 0.012, f3(y), ha="center", fontsize=8, color=INK)
            ax.set_ylim(0.40, 0.60)
            panel_label(ax, "b  Trust in AI accuracy, users")
            ax.set_ylabel("Mean, 0–1 scale")
        else:
            ok = tr["year"] != 2024
            ax.errorbar(tr["year"], tr["mean_gap_h"], yerr=[tr["mean_gap_h"] - tr["ci_low"], tr["ci_high"] - tr["mean_gap_h"]], fmt="none",
                        ecolor=C[1], elinewidth=2, zorder=2)
            ax.plot(tr.loc[ok, "year"], tr.loc[ok, "mean_gap_h"], "o", ms=7, color=C[1], mec=SURF, mew=2, zorder=3)
            ax.plot(tr.loc[~ok, "year"], tr.loc[~ok, "mean_gap_h"], "o", ms=7, mfc=SURF, mec=C[1], mew=1.8, zorder=3)
            for x, y in zip(tr["year"], tr["mean_gap_h"]):
                ax.text(x + 0.12, y, f3(y), va="center", fontsize=8, color=INK)
            ax.text(2024, 0.22, "not comparable:\nonly AI users\nasked about trust", ha="center", va="top",
                    fontsize=7.5, color=INK2)
            ax.set_ylim(0, 0.6)
            panel_label(ax, "c  Trust–use gap (pre-registered)")
            ax.set_ylabel("Use minus trust, 0–1 scale")
        ax.set_xticks(yrs, [str(y) for y in yrs])
        ax.set_xlim(yrs[0] - 0.4, yrs[-1] + 0.4)
        clean(ax, "y")
    header(fig, "AI use keeps rising while trust among users keeps falling",
           "a, b: post-hoc descriptive (not pre-registered). c: pre-registered harmonised gap, 95% CI")
    footer(fig, SRC_ALL + " Trust item: AIBen (2023), AIAcc (2024, 2025). n = 46,859 / 28,087 / 25,690 (c).")
    save(fig, "Fig4_11_trend_2023_2025", "AI use, trust among users and the harmonised trust-use gap, 2023-2025 (RO5, H5d; panels a-b post-hoc).")


def main() -> None:
    setup()
    for f in (fig01_samples, fig02_scoreboard, fig03_efa, fig04_reliability, fig05_fit, fig06_model_selection, fig07_profiles,
              fig08_path, fig09_forest, fig10_drivers, fig11_trend):
        f()
        print("ok", f.__name__)
    lines = ["# Chapter 4 figures", "", "Built by `src/19_figures.py` from the files in `outputs/results/` only. Each figure is saved as PNG (300 dpi) "
             "and PDF (vector). Contains information from the Stack Overflow Developer Survey 2023-2025, made available under the ODbL v1.0.", "",
             "| File | Caption |", "|---|---|"] + [f"| `{s}` | {c} |" for s, c in CAPTIONS]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
