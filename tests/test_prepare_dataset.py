import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_dataset import prepare_dataset


@pytest.fixture
def sample_hillstrom_rows():
    return pd.DataFrame(
        [
            {
                "recency": 1, "history_segment": "1) $0 - $100", "history": 50.0,
                "mens": 0, "womens": 1, "zip_code": "Rural", "newbie": 1,
                "channel": "Web", "segment": "No E-Mail", "visit": 1,
                "conversion": 1, "spend": 50.0,
            },
            {
                "recency": 4, "history_segment": "2) $100 - $200", "history": 150.0,
                "mens": 1, "womens": 0, "zip_code": "Surburban", "newbie": 0,
                "channel": "Phone", "segment": "Mens E-Mail", "visit": 1,
                "conversion": 0, "spend": 0.0,
            },
            {
                "recency": 12, "history_segment": "7) $1,000 +", "history": 1200.0,
                "mens": 1, "womens": 1, "zip_code": "Urban", "newbie": 0,
                "channel": "Multichannel", "segment": "Womens E-Mail", "visit": 1,
                "conversion": 1, "spend": 100.0,
            },
        ]
    )


def test_prepare_dataset_creates_features_and_preserves_randomized_arms(sample_hillstrom_rows):
    raw = pd.concat([sample_hillstrom_rows, sample_hillstrom_rows.iloc[[0]]], ignore_index=True)

    processed, profile = prepare_dataset(raw)

    assert len(processed) == 4
    assert processed.shape[1] == 21
    assert processed["treatment"].tolist() == [0, 1, 1, 0]
    assert processed["arm_code"].tolist() == [0, 1, 2, 0]
    assert processed["history_segment_ordinal"].tolist() == [1, 2, 7, 1]
    assert processed["recency_band_code"].tolist() == [1, 2, 4, 1]
    assert processed["prior_category_breadth"].tolist() == [1, 1, 2, 1]
    assert processed[["zip_rural", "zip_suburban", "zip_urban"]].sum(axis=1).tolist() == [1, 1, 1, 1]
    assert processed[["channel_phone", "channel_web", "channel_multichannel"]].sum(axis=1).tolist() == [1, 1, 1, 1]
    assert profile["exact_duplicate_rows_retained"] == 1
    assert profile["feature_groups"]["assignment"] == ["treatment", "arm_code"]
    assert profile["feature_groups"]["outcomes"] == ["visit", "conversion", "spend"]


def test_prepare_dataset_rejects_missing_values(sample_hillstrom_rows):
    raw = sample_hillstrom_rows.copy()
    raw.loc[0, "history"] = float("nan")

    with pytest.raises(ValueError, match="Missing values"):
        prepare_dataset(raw)


def test_prepare_dataset_rejects_inconsistent_conversion(sample_hillstrom_rows):
    raw = sample_hillstrom_rows.copy()
    raw.loc[0, "spend"] = 0.0

    with pytest.raises(ValueError, match="conversion must equal"):
        prepare_dataset(raw)
