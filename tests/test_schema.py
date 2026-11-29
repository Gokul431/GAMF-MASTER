"""Unit tests for questionnaire schema validation and Likert cleaning."""

import numpy as np
import pandas as pd
import pytest

from gamf.config import DIMENSIONS, MATURITY_ITEMS
from gamf.data.synthetic import generate_synthetic_survey
from gamf.schema import load_questionnaire_spec, validate_and_clean_likert_responses


def test_questionnaire_has_54_items_and_30_maturity_indicators():
    specs = load_questionnaire_spec()
    assert len(specs) == 54
    assert len(MATURITY_ITEMS) == 30
    assert set(DIMENSIONS.keys()) == {"D1", "D2", "D3", "D4", "D5", "D6", "D7"}


def test_likert_validator_separates_na_and_rejects_out_of_range():
    _, _, _ = generate_synthetic_survey(n_firms=100, respondents_per_firm=2, save_outputs=False)
    sample = pd.DataFrame({col: [1, 3, "Not sure / Not applicable", 5] for col in MATURITY_ITEMS})
    for col in [f"Q{i}" for i in range(37, 49)]:
        sample[col] = [2, 3, 4, 5]

    cleaned, na_mask, report = validate_and_clean_likert_responses(sample)
    assert np.isnan(cleaned.loc[2, "Q07"])
    assert bool(na_mask.loc[2, "Q07_is_na"]) is True
    assert bool(na_mask.loc[0, "Q07_is_na"]) is False
    assert report["n_rows"] == 4

    bad = sample.copy()
    bad.loc[0, "Q07"] = 6
    with pytest.raises(ValueError, match="out-of-range"):
        validate_and_clean_likert_responses(bad)

