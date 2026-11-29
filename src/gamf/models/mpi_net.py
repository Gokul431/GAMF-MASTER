"""Algorithm 3: MPI-Net Stacked Predictive Ensemble (XGBoost, LightGBM, Random Forest) + SHAP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from gamf.config import DIMENSIONS, RANDOM_SEED

CONTEXT_CAT_COLS = ["Q04", "Q05", "Q06", "Q49", "Q54"]
DIM_COLS = list(DIMENSIONS.keys())


@dataclass
class MPINetModelBundle:
    target_name: str
    feature_cols: list[str]
    dim_cols: list[str]
    cat_cols: list[str]
    preprocessor: ColumnTransformer
    stacked_model: StackingRegressor
    default_context: dict[str, str]
    cv_metrics: pd.DataFrame
    oof_predictions: np.ndarray
    oof_actuals: np.ndarray

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict target score for a DataFrame containing D1..D7 and optional context columns."""
        work = df.copy()
        for col, val in self.default_context.items():
            if col not in work.columns:
                work[col] = val
        x_trans = self.preprocessor.transform(work[self.feature_cols])
        return self.stacked_model.predict(x_trans)

    def explain_shap(self, df: pd.DataFrame, max_rows: int = 200) -> dict[str, Any]:
        """Compute exact meta-weighted SHAP values across the stacked ensemble's tree base learners."""
        work = df.copy().iloc[:max_rows]
        for col, val in self.default_context.items():
            if col not in work.columns:
                work[col] = val
        x_trans = self.preprocessor.transform(work[self.feature_cols])
        if hasattr(x_trans, "toarray"):
            x_trans = x_trans.toarray()
        feature_names = list(self.preprocessor.get_feature_names_out())

        meta = self.stacked_model.final_estimator_
        meta_weights = np.asarray(meta.coef_, dtype=float)

        base_shaps: list[np.ndarray] = []
        base_values: list[float] = []
        for est in self.stacked_model.estimators_:
            explainer = shap.TreeExplainer(est)
            sv = np.asarray(explainer.shap_values(x_trans), dtype=float)
            ev = float(np.atleast_1d(explainer.expected_value)[0])
            base_shaps.append(sv)
            base_values.append(ev)

        combined_shap = np.zeros_like(base_shaps[0])
        combined_base = float(meta.intercept_)
        for w, sv, bv in zip(meta_weights, base_shaps, base_values):
            combined_shap += w * sv
            combined_base += w * bv

        # Aggregate SHAP back to original feature groups (D1..D7 + categorical groups)
        dim_shap = np.zeros((len(work), len(self.dim_cols)), dtype=float)
        for j, d in enumerate(self.dim_cols):
            matches = [idx for idx, fname in enumerate(feature_names) if fname.endswith(f"__{d}") or fname == d]
            if matches:
                dim_shap[:, j] = combined_shap[:, matches].sum(axis=1)

        preds = self.stacked_model.predict(x_trans)
        return {
            "feature_names": feature_names,
            "shap_values": combined_shap,
            "base_value": combined_base,
            "predictions": preds,
            "dimension_cols": self.dim_cols,
            "dimension_shap": dim_shap,
            "meta_weights": {
                name: float(w)
                for (name, _), w in zip(self.stacked_model.estimators, meta_weights)
            },
        }


def _build_preprocessor(dim_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    transformers = [("num", num_pipe, dim_cols)]
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_stacked_regressor(seed: int = RANDOM_SEED) -> StackingRegressor:
    estimators = [
        (
            "xgb",
            XGBRegressor(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=seed,
                n_jobs=1,
                verbosity=0,
            ),
        ),
        (
            "lgbm",
            LGBMRegressor(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            ),
        ),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=1,
            ),
        ),
    ]
    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 2, 15)),
        cv=5,
        n_jobs=1,
    )


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def train_mpi_net(
    df: pd.DataFrame,
    target_col: str,
    group_col: str = "firm_id",
    include_context: bool = True,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> MPINetModelBundle:
    """Train and evaluate MPI-Net with strict firm-grouped K-fold cross-validation."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame.")

    valid_df = df.dropna(subset=[target_col]).reset_index(drop=True)
    cat_cols = [c for c in CONTEXT_CAT_COLS if include_context and c in valid_df.columns]
    feature_cols = DIM_COLS + cat_cols

    default_context = {
        c: str(valid_df[c].mode().iloc[0]) if not valid_df[c].mode().empty else "Other"
        for c in cat_cols
    }

    x_df = valid_df[feature_cols]
    y = valid_df[target_col].to_numpy(dtype=float)
    groups = valid_df[group_col].to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    oof_stack = np.zeros(len(valid_df), dtype=float)
    oof_base: dict[str, np.ndarray] = {name: np.zeros(len(valid_df), dtype=float) for name in ("xgb", "lgbm", "rf")}
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(x_df, y, groups=groups), start=1):
        # Guarantee zero firm_id leakage between train and validation folds
        tr_groups = set(groups[tr_idx])
        va_groups = set(groups[va_idx])
        if tr_groups & va_groups:
            raise AssertionError(f"Group leakage detected in fold {fold_idx}!")

        prep = _build_preprocessor(DIM_COLS, cat_cols)
        x_tr = prep.fit_transform(x_df.iloc[tr_idx])
        x_va = prep.transform(x_df.iloc[va_idx])
        y_tr, y_va = y[tr_idx], y[va_idx]

        stack = _build_stacked_regressor(seed=seed)
        stack.fit(x_tr, y_tr)
        pred_stack = stack.predict(x_va)
        oof_stack[va_idx] = pred_stack

        row_metrics = _regression_metrics(y_va, pred_stack)
        fold_rows.append({"fold": fold_idx, "model": "MPI-Net (Stacked)", **row_metrics})

        for (bname, _), est in zip(stack.estimators, stack.estimators_):
            bpred = est.predict(x_va)
            oof_base[bname][va_idx] = bpred
            bm = _regression_metrics(y_va, bpred)
            fold_rows.append({"fold": fold_idx, "model": bname.upper(), **bm})

    # Overall OOF summary rows
    for bname, preds in oof_base.items():
        fold_rows.append({"fold": 0, "model": f"{bname.upper()} (OOF)", **_regression_metrics(y, preds)})
    fold_rows.append({"fold": 0, "model": "MPI-Net (OOF)", **_regression_metrics(y, oof_stack)})

    # Fit final production bundle on full dataset
    final_prep = _build_preprocessor(DIM_COLS, cat_cols)
    x_full = final_prep.fit_transform(x_df)
    final_stack = _build_stacked_regressor(seed=seed)
    final_stack.fit(x_full, y)

    return MPINetModelBundle(
        target_name=target_col,
        feature_cols=feature_cols,
        dim_cols=DIM_COLS,
        cat_cols=cat_cols,
        preprocessor=final_prep,
        stacked_model=final_stack,
        default_context=default_context,
        cv_metrics=pd.DataFrame(fold_rows),
        oof_predictions=oof_stack,
        oof_actuals=y,
    )

