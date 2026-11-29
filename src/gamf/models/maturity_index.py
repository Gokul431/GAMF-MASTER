"""Algorithm 1: Fuzzy AHP, Entropy Weight Method, and Hybrid GenAI Maturity Index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from gamf.config import DIMENSIONS

# Random Consistency Index (Saaty, 1980) for n = 1..10
SAATY_RI: dict[int, float] = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}

# Default pairwise matrix: all seven dimensions equally important (every comparison = 1, CR = 0).
# No dimension priorities are assumed. Expert-based weights come from the expert panel
# (`load_expert_judgments` + `aggregate_expert_panel`, analysed in src/21_expert_panel.py).
DEFAULT_DIMENSION_PRIORITIES = np.ones(7, dtype=float)
DEFAULT_SAATY_CRISP_MATRIX = DEFAULT_DIMENSION_PRIORITIES[:, None] / DEFAULT_DIMENSION_PRIORITIES[None, :]

AHP_SOURCE_EQUAL_WEIGHTS = "equal_weights_default"
AHP_SOURCE_EXPERT_PANEL = "expert_panel"

# Columns of the expert pairwise-comparison form (one row per expert x dimension pair)
PAIRWISE_FORM_COLUMNS: list[str] = [
    "expert_id",
    "dim_a",
    "label_a",
    "dim_b",
    "label_b",
    "more_important",
    "intensity",
]

# Standard Saaty linguistic scale -> triangular fuzzy numbers (l, m, u) uses spread +/-1, i.e. fuzziness = 2.0
STANDARD_TFN_FUZZINESS: float = 2.0


@dataclass(frozen=True)
class FuzzyAHPResult:
    dimension_codes: list[str]
    weights: np.ndarray
    fuzzy_weights: np.ndarray  # shape (n, 3) -> (l, m, u)
    lambda_max: float
    ci: float
    cr: float
    is_consistent: bool


def saaty_crisp_to_tfn_matrix(crisp_matrix: np.ndarray, fuzziness: float = 1.0) -> np.ndarray:
    """Convert an n x n positive reciprocal crisp matrix into Triangular Fuzzy Numbers (l, m, u).

    For a_ij >= 1: l = max(1, m - fuzziness) when m > 1 else 1, u = min(9, m + fuzziness);
    for a_ij < 1: reciprocal TFN (1/u_ji, 1/m_ji, 1/l_ji), preserving exact fuzzy reciprocity.
    """
    n = crisp_matrix.shape[0]
    if crisp_matrix.shape != (n, n):
        raise ValueError("Pairwise comparison matrix must be square.")
    if np.any(crisp_matrix <= 0):
        raise ValueError("Pairwise comparison matrix entries must be strictly positive.")

    tfn = np.ones((n, n, 3), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            val = float(crisp_matrix[i, j])
            if val >= 1.0:
                m = val
                l = 1.0 if np.isclose(m, 1.0) else max(1.0, m - fuzziness * 0.5)
                u = 1.0 if np.isclose(m, 1.0) else min(9.0, m + fuzziness * 0.5)
                tfn[i, j] = [l, m, u]
                tfn[j, i] = [1.0 / u, 1.0 / m, 1.0 / l]
            else:
                inv = 1.0 / val
                m = inv
                l = 1.0 if np.isclose(m, 1.0) else max(1.0, m - fuzziness * 0.5)
                u = 1.0 if np.isclose(m, 1.0) else min(9.0, m + fuzziness * 0.5)
                tfn[j, i] = [l, m, u]
                tfn[i, j] = [1.0 / u, 1.0 / m, 1.0 / l]
    return tfn


def saaty_consistency(crisp_matrix: np.ndarray) -> tuple[float, float, float]:
    """Return (lambda_max, CI, CR) of a positive reciprocal crisp pairwise matrix (Saaty, 1980)."""
    mat = np.asarray(crisp_matrix, dtype=float)
    n = mat.shape[0]
    lambda_max = float(np.max(np.real(np.linalg.eigvals(mat))))
    ci = 0.0 if n <= 1 else max(0.0, float((lambda_max - n) / (n - 1)))
    ri = SAATY_RI.get(n, 1.49)
    cr = 0.0 if ri == 0.0 else float(ci / ri)
    return lambda_max, ci, cr


def eigenvector_priorities(crisp_matrix: np.ndarray) -> np.ndarray:
    """Classical (crisp) AHP priority vector: normalized principal right eigenvector."""
    vals, vecs = np.linalg.eig(np.asarray(crisp_matrix, dtype=float))
    vec = np.abs(np.real(vecs[:, int(np.argmax(np.real(vals)))]))
    return vec / vec.sum()


def compute_fuzzy_ahp_weights(
    crisp_matrix: np.ndarray = DEFAULT_SAATY_CRISP_MATRIX,
    tfn_matrix: np.ndarray | None = None,
    dimension_codes: list[str] | None = None,
    cr_threshold: float = 0.10,
) -> FuzzyAHPResult:
    """Compute Fuzzy AHP weights via Buckley's fuzzy geometric mean + Center-of-Area defuzzification.

    Also verifies Saaty Consistency Ratio (CR < 0.10) on the modal crisp matrix.
    """
    codes = dimension_codes or list(DIMENSIONS.keys())
    if tfn_matrix is None:
        tfn = saaty_crisp_to_tfn_matrix(np.asarray(crisp_matrix, dtype=float))
    else:
        tfn = np.asarray(tfn_matrix, dtype=float)

    n = tfn.shape[0]
    if tfn.shape != (n, n, 3):
        raise ValueError("tfn_matrix must have shape (n, n, 3).")
    if len(codes) != n:
        raise ValueError(f"Expected {n} dimension codes, got {len(codes)}.")

    # Crisp modal matrix consistency check via principal right eigenvector
    lambda_max, ci, cr = saaty_consistency(tfn[:, :, 1])
    is_consistent = cr < cr_threshold

    if not is_consistent:
        raise ValueError(f"Fuzzy AHP pairwise matrix failed consistency check: CR={cr:.4f} >= {cr_threshold}")

    # Buckley's fuzzy geometric mean: r_i = (prod_j a_ij)^(1/n)
    geom_l = np.prod(tfn[:, :, 0], axis=1) ** (1.0 / n)
    geom_m = np.prod(tfn[:, :, 1], axis=1) ** (1.0 / n)
    geom_u = np.prod(tfn[:, :, 2], axis=1) ** (1.0 / n)

    sum_l, sum_m, sum_u = float(np.sum(geom_l)), float(np.sum(geom_m)), float(np.sum(geom_u))
    # Fuzzy weight: w_i = r_i (x) (sum r_k)^(-1) = (l_i / sum_u, m_i / sum_m, u_i / sum_l)
    fuzzy_w = np.column_stack([geom_l / sum_u, geom_m / sum_m, geom_u / sum_l])

    # Center-of-Area (COA) defuzzification + exact normalization
    crisp_w = fuzzy_w.mean(axis=1)
    crisp_w = crisp_w / crisp_w.sum()

    return FuzzyAHPResult(
        dimension_codes=codes,
        weights=crisp_w,
        fuzzy_weights=fuzzy_w,
        lambda_max=lambda_max,
        ci=ci,
        cr=cr,
        is_consistent=is_consistent,
    )


@dataclass(frozen=True)
class ExpertPanelResult:
    """Outcome of aggregating several experts' Fuzzy AHP pairwise judgments."""

    ahp: FuzzyAHPResult
    expert_table: pd.DataFrame  # one row per expert: CR, consistency flag, inclusion, crisp weights
    aggregated_tfn: np.ndarray  # (n, n, 3) geometric-mean TFN matrix of included experts
    included_experts: list[str]
    excluded_experts: list[str]
    kendall_w: float
    kendall_chi2: float
    kendall_p: float


def build_pairwise_form(
    expert_ids: list[str] | None = None,
    dimension_codes: list[str] | None = None,
) -> pd.DataFrame:
    """Blank expert pairwise-comparison form: one row per expert x unordered dimension pair.

    Experts fill `more_important` with dim_a, dim_b or "equal" and `intensity` with the Saaty
    1-9 scale (1 = equal, 3 = moderate, 5 = strong, 7 = very strong, 9 = extreme; 2/4/6/8 between).
    """
    from gamf.config import DIMENSION_LABELS

    codes = dimension_codes or list(DIMENSIONS.keys())
    ids = expert_ids or ["E01"]
    rows = [
        {
            "expert_id": eid,
            "dim_a": a,
            "label_a": DIMENSION_LABELS.get(a, a),
            "dim_b": b,
            "label_b": DIMENSION_LABELS.get(b, b),
            "more_important": None,
            "intensity": None,
        }
        for eid in ids
        for i, a in enumerate(codes)
        for b in codes[i + 1 :]
    ]
    # Answer columns are generic objects so they accept either text or numbers when filled in
    return pd.DataFrame(rows, columns=PAIRWISE_FORM_COLUMNS).astype({"more_important": object, "intensity": object})


def judgments_to_matrices(
    form: pd.DataFrame,
    dimension_codes: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Convert a completed pairwise form into one positive reciprocal crisp matrix per expert.

    Raises ValueError on missing pairs, invalid intensities, or ambiguous preference entries.
    """
    codes = dimension_codes or list(DIMENSIONS.keys())
    pos = {c: i for i, c in enumerate(codes)}
    n = len(codes)
    required = {"expert_id", "dim_a", "dim_b", "more_important", "intensity"}
    missing_cols = required - set(form.columns)
    if missing_cols:
        raise ValueError(f"Pairwise form missing columns: {sorted(missing_cols)}")

    matrices: dict[str, np.ndarray] = {}
    for expert_id, sub in form.groupby("expert_id", sort=True):
        mat = np.ones((n, n), dtype=float)
        seen: set[frozenset[str]] = set()
        for row in sub.itertuples(index=False):
            a, b = str(row.dim_a).strip(), str(row.dim_b).strip()
            if a not in pos or b not in pos or a == b:
                raise ValueError(f"Expert {expert_id}: invalid dimension pair ({a}, {b}).")
            pair = frozenset((a, b))
            if pair in seen:
                raise ValueError(f"Expert {expert_id}: duplicate judgment for pair ({a}, {b}).")
            seen.add(pair)

            try:
                intensity = float(row.intensity)
            except (TypeError, ValueError):
                raise ValueError(f"Expert {expert_id}: intensity for ({a}, {b}) is not a number.") from None
            if not (1.0 <= intensity <= 9.0) or not float(intensity).is_integer():
                raise ValueError(f"Expert {expert_id}: intensity for ({a}, {b}) must be an integer 1-9.")

            winner = str(row.more_important).strip()
            if winner.lower() == "equal" or intensity == 1.0:
                ratio = 1.0
            elif winner == a:
                ratio = intensity
            elif winner == b:
                ratio = 1.0 / intensity
            else:
                raise ValueError(
                    f"Expert {expert_id}: more_important for ({a}, {b}) must be '{a}', '{b}' or 'equal'."
                )
            mat[pos[a], pos[b]] = ratio
            mat[pos[b], pos[a]] = 1.0 / ratio

        expected = n * (n - 1) // 2
        if len(seen) != expected:
            raise ValueError(f"Expert {expert_id}: answered {len(seen)} of {expected} required pairs.")
        matrices[str(expert_id)] = mat
    if not matrices:
        raise ValueError("Pairwise form contains no expert judgments.")
    return matrices


def load_expert_judgments(path, dimension_codes: list[str] | None = None) -> dict[str, np.ndarray]:
    """Load a completed pairwise form (.csv or .xlsx) into per-expert crisp matrices."""
    from pathlib import Path

    p = Path(path)
    form = pd.read_excel(p) if p.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(p)
    form = form.dropna(subset=["expert_id"])
    return judgments_to_matrices(form, dimension_codes=dimension_codes)


def kendall_w(rank_matrix: np.ndarray) -> tuple[float, float, float]:
    """Kendall's coefficient of concordance for an (m raters x n items) matrix of scores.

    Returns (W, chi-square, p-value). Scores are converted to average ranks per rater.
    """
    from scipy.stats import chi2, rankdata

    scores = np.asarray(rank_matrix, dtype=float)
    m, n = scores.shape
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    ranks = np.vstack([rankdata(row) for row in scores])
    rank_sums = ranks.sum(axis=0)
    s = float(np.sum((rank_sums - rank_sums.mean()) ** 2))
    w = 12.0 * s / (m**2 * (n**3 - n))
    chi_sq = m * (n - 1) * w
    p_val = float(chi2.sf(chi_sq, df=n - 1))
    return float(w), float(chi_sq), p_val


def aggregate_expert_panel(
    expert_matrices: dict[str, np.ndarray],
    dimension_codes: list[str] | None = None,
    cr_threshold: float = 0.10,
    fuzziness: float = STANDARD_TFN_FUZZINESS,
    exclude_inconsistent: bool = True,
) -> ExpertPanelResult:
    """Aggregate a panel of experts' judgments into one Fuzzy AHP weight vector.

    1. Saaty CR is checked for every expert; experts with CR >= threshold are excluded (default).
    2. Each included expert's crisp matrix is fuzzified to TFNs (standard scale: k -> (k-1, k, k+1)).
    3. TFNs are aggregated element-wise by geometric mean (Buckley, 1985), which preserves reciprocity.
    4. Buckley fuzzy geometric-mean weights + Center-of-Area defuzzification on the aggregate.
    5. Panel agreement is reported with Kendall's W on the experts' crisp priority vectors.
    """
    codes = dimension_codes or list(DIMENSIONS.keys())
    if not expert_matrices:
        raise ValueError("At least one expert matrix is required.")

    rows: list[dict[str, Any]] = []
    included: list[str] = []
    excluded: list[str] = []
    crisp_weight_rows: list[np.ndarray] = []
    tfns: list[np.ndarray] = []
    for expert_id, mat in expert_matrices.items():
        mat = np.asarray(mat, dtype=float)
        if mat.shape != (len(codes), len(codes)):
            raise ValueError(f"Expert {expert_id}: matrix shape {mat.shape} does not match {len(codes)} dimensions.")
        lam, ci, cr = saaty_consistency(mat)
        consistent = cr < cr_threshold
        keep = consistent or not exclude_inconsistent
        w = eigenvector_priorities(mat)
        rows.append(
            {
                "expert_id": expert_id,
                "lambda_max": lam,
                "ci": ci,
                "cr": cr,
                "is_consistent": consistent,
                "included": keep,
                **{f"w_{c}": float(x) for c, x in zip(codes, w)},
            }
        )
        if keep:
            included.append(expert_id)
            crisp_weight_rows.append(w)
            tfns.append(saaty_crisp_to_tfn_matrix(mat, fuzziness=fuzziness))
        else:
            excluded.append(expert_id)

    if not included:
        raise ValueError(
            f"No expert passed the consistency check (CR < {cr_threshold}); ask experts to revise their judgments."
        )

    stack = np.stack(tfns)  # (experts, n, n, 3)
    agg_tfn = np.exp(np.mean(np.log(stack), axis=0))
    # Geometric mean of the l's of a_ij equals 1 / geometric mean of the u's of a_ji -> exact reciprocity kept
    ahp = compute_fuzzy_ahp_weights(tfn_matrix=agg_tfn, dimension_codes=codes, cr_threshold=cr_threshold)
    w_stat, chi_sq, p_val = kendall_w(np.vstack(crisp_weight_rows))

    return ExpertPanelResult(
        ahp=ahp,
        expert_table=pd.DataFrame(rows),
        aggregated_tfn=agg_tfn,
        included_experts=included,
        excluded_experts=excluded,
        kendall_w=w_stat,
        kendall_chi2=chi_sq,
        kendall_p=p_val,
    )


def compute_entropy_weights(
    data: pd.DataFrame | np.ndarray,
    dimension_codes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute objective indicator/dimension weights via Shannon Entropy Weight Method (EWM).

    Steps:
        1. Min-max normalize each column j to [0, 1] (plus small positive offset if all values equal).
        2. Column-sum normalize p_ij = z_ij / sum_i z_ij.
        3. Entropy e_j = -(1 / ln(n)) * sum_i p_ij ln(p_ij), defining 0 * ln(0) = 0.
        4. Divergence d_j = 1 - e_j; weights w_j = d_j / sum_k d_k.
    """
    codes = dimension_codes or list(DIMENSIONS.keys())
    if isinstance(data, pd.DataFrame):
        mat = data[codes].to_numpy(dtype=float)
    else:
        mat = np.asarray(data, dtype=float)

    if np.isnan(mat).any():
        raise ValueError("Entropy Weight Method input matrix must not contain NaN values.")
    n, m = mat.shape
    if n < 2:
        raise ValueError("Entropy Weight Method requires at least 2 observations.")

    col_min = mat.min(axis=0)
    col_max = mat.max(axis=0)
    span = col_max - col_min
    # Positive min-max normalization; constant columns receive uniform 1.0
    norm = np.where(span > 0, (mat - col_min) / np.where(span > 0, span, 1.0), 1.0)
    # Shift slightly above 0 only to keep column sums strictly positive while preserving 0*ln(0)=0
    col_sums = norm.sum(axis=0)
    p = np.where(col_sums > 0, norm / np.where(col_sums > 0, col_sums, 1.0), 1.0 / n)

    with np.errstate(divide="ignore", invalid="ignore"):
        plnp = np.where(p > 0.0, p * np.log(p), 0.0)

    k = 1.0 / np.log(n)
    entropy = -k * plnp.sum(axis=0)
    divergence = np.maximum(0.0, 1.0 - entropy)
    if np.isclose(divergence.sum(), 0.0):
        weights = np.full(m, 1.0 / m)
    else:
        weights = divergence / divergence.sum()

    return {
        "dimension_codes": codes,
        "entropy": entropy,
        "divergence": divergence,
        "weights": weights,
    }


def compute_hybrid_weights(
    ahp_weights: np.ndarray,
    ewm_weights: np.ndarray,
    alpha: float = 0.5,
    method: str = "multiplicative",
) -> np.ndarray:
    """Combine subjective Fuzzy AHP weights and objective EWM weights.

    Args:
        ahp_weights: Subjective weight vector summing to 1.
        ewm_weights: Objective weight vector summing to 1.
        alpha: Convex mixing coefficient in [0, 1] (used when method='convex').
        method: 'multiplicative' (normalized Hadamard product) or 'convex' (alpha*AHP + (1-alpha)*EWM).
    """
    w_a = np.asarray(ahp_weights, dtype=float)
    w_e = np.asarray(ewm_weights, dtype=float)
    if w_a.shape != w_e.shape:
        raise ValueError("AHP and EWM weight vectors must have identical shapes.")

    if method == "multiplicative":
        prod = w_a * w_e
        if np.isclose(prod.sum(), 0.0):
            return 0.5 * (w_a + w_e)
        return prod / prod.sum()
    if method == "convex":
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must lie in [0, 1].")
        comb = alpha * w_a + (1.0 - alpha) * w_e
        return comb / comb.sum()
    raise ValueError(f"Unsupported hybrid weighting method: {method}")


def compute_hybrid_maturity_index(
    firm_df: pd.DataFrame,
    alpha: float = 0.5,
    hybrid_method: str = "multiplicative",
    crisp_matrix: np.ndarray = DEFAULT_SAATY_CRISP_MATRIX,
    expert_panel: ExpertPanelResult | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Algorithm 1 end-to-end on a firm-level DataFrame containing D1..D7 scores.

    Fuzzy AHP weights come from `expert_panel` when given (real panel judgments); otherwise from
    `crisp_matrix`, which defaults to equal importance of all dimensions.
    """
    dim_codes = list(DIMENSIONS.keys())
    missing = [c for c in dim_codes if c not in firm_df.columns]
    if missing:
        raise ValueError(f"firm_df missing dimension score columns: {missing}")

    if expert_panel is not None:
        ahp_res = expert_panel.ahp
        ahp_source = AHP_SOURCE_EXPERT_PANEL
    else:
        ahp_res = compute_fuzzy_ahp_weights(crisp_matrix=crisp_matrix, dimension_codes=dim_codes)
        is_default = np.allclose(np.asarray(crisp_matrix, dtype=float), DEFAULT_SAATY_CRISP_MATRIX)
        ahp_source = AHP_SOURCE_EQUAL_WEIGHTS if is_default else "user_supplied_matrix"
    ewm_res = compute_entropy_weights(firm_df, dimension_codes=dim_codes)

    w_mult = compute_hybrid_weights(ahp_res.weights, ewm_res["weights"], method="multiplicative")
    w_conv = compute_hybrid_weights(ahp_res.weights, ewm_res["weights"], alpha=alpha, method="convex")
    active_weights = w_mult if hybrid_method == "multiplicative" else w_conv

    mat = firm_df[dim_codes].to_numpy(dtype=float)
    scored = firm_df.copy()
    scored["hybrid_maturity_index"] = mat @ active_weights
    scored["hybrid_maturity_index_100"] = ((scored["hybrid_maturity_index"] - 1.0) / 4.0) * 100.0
    scored["ahp_only_index"] = mat @ ahp_res.weights
    scored["ewm_only_index"] = mat @ ewm_res["weights"]
    scored["convex_hybrid_index"] = mat @ w_conv

    # Sensitivity analysis across alpha in [0, 1]
    alpha_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    sensitivity: dict[str, list[float]] = {}
    for a in alpha_grid:
        w_a = compute_hybrid_weights(ahp_res.weights, ewm_res["weights"], alpha=a, method="convex")
        sensitivity[f"alpha_{a:.2f}"] = [round(float(x), 5) for x in w_a]

    metadata = {
        "dimension_codes": dim_codes,
        "ahp_source": ahp_source,
        "expert_panel": None
        if expert_panel is None
        else {
            "n_experts": len(expert_panel.included_experts) + len(expert_panel.excluded_experts),
            "included_experts": expert_panel.included_experts,
            "excluded_experts": expert_panel.excluded_experts,
            # Kendall's W is undefined (NaN) with fewer than two included experts -> stored as null
            "kendall_w": None if np.isnan(expert_panel.kendall_w) else round(expert_panel.kendall_w, 6),
            "kendall_p": None if np.isnan(expert_panel.kendall_p) else round(expert_panel.kendall_p, 6),
        },
        "fuzzy_ahp": {
            "weights": {c: round(float(w), 6) for c, w in zip(dim_codes, ahp_res.weights)},
            "lambda_max": round(ahp_res.lambda_max, 6),
            "ci": round(ahp_res.ci, 6),
            "cr": round(ahp_res.cr, 6),
            "is_consistent": ahp_res.is_consistent,
        },
        "entropy_ewm": {
            "weights": {c: round(float(w), 6) for c, w in zip(dim_codes, ewm_res["weights"])},
            "entropy": {c: round(float(e), 6) for c, e in zip(dim_codes, ewm_res["entropy"])},
            "divergence": {c: round(float(d), 6) for c, d in zip(dim_codes, ewm_res["divergence"])},
        },
        "hybrid_multiplicative_weights": {c: round(float(w), 6) for c, w in zip(dim_codes, w_mult)},
        "hybrid_convex_weights": {c: round(float(w), 6) for c, w in zip(dim_codes, w_conv)},
        "active_method": hybrid_method,
        "alpha_sensitivity": sensitivity,
    }
    return scored, metadata

