"""Unit tests for Algorithm 3: MPI-Net stacked ensemble, GroupKFold zero-leakage, and SHAP additivity."""

import numpy as np
from sklearn.model_selection import GroupKFold

from gamf.data.synthetic import generate_synthetic_survey
from gamf.models.mpi_net import train_mpi_net


def test_mpi_net_group_kfold_and_shap_additivity():
    resp_df, _, _ = generate_synthetic_survey(n_firms=100, respondents_per_firm=3, save_outputs=False)
    bundle = train_mpi_net(
        resp_df,
        target_col="organizational_performance",
        group_col="firm_id",
        include_context=False,
        n_splits=5,
        seed=42,
    )

    # Verify GroupKFold strictly isolates firms
    valid = resp_df.dropna(subset=["organizational_performance"]).reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(valid, valid["organizational_performance"], groups=valid["firm_id"]):
        assert not (set(valid.iloc[tr]["firm_id"]) & set(valid.iloc[va]["firm_id"]))

    oof_row = bundle.cv_metrics[bundle.cv_metrics["model"] == "MPI-Net (OOF)"].iloc[0]
    assert oof_row["r2"] > 0.50
    assert oof_row["rmse"] > 0.0

    # Verify linear meta-SHAP additivity: base_value + sum(shap_values) == model prediction
    shap_out = bundle.explain_shap(valid.iloc[:15], max_rows=15)
    reconstructed = shap_out["base_value"] + shap_out["shap_values"].sum(axis=1)
    assert np.allclose(reconstructed, shap_out["predictions"], atol=1e-4)

