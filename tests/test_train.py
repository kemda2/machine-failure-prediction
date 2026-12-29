import numpy as np
import pandas as pd
import pytest

from train import FEATURES, build_model, prepare_features

LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


@pytest.fixture
def raw():
    """Small random table with the same columns as the real dataset."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature": rng.normal(300, 2, n),
            "Process temperature": rng.normal(310, 1.5, n),
            "Rotational speed": rng.integers(1200, 2800, n),
            "Torque": rng.normal(40, 10, n),
            "Tool wear": rng.integers(0, 250, n),
        }
    )
    for col in LEAKAGE_COLUMNS:
        df[col] = rng.integers(0, 2, n)
    return df


def test_leakage_columns_are_removed(raw):
    X = prepare_features(raw)
    assert list(X.columns) == FEATURES
    assert not {c.lower() for c in LEAKAGE_COLUMNS} & set(X.columns)


def test_type_is_encoded_without_missing_values(raw):
    X = prepare_features(raw)
    assert set(X["type"]) <= {0, 1, 2}
    assert X["type"].notna().all()


def test_input_table_is_not_modified(raw):
    before = raw.copy()
    prepare_features(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_predictions_are_probabilities(raw):
    X = prepare_features(raw)
    y = (raw["Torque"] > 45).astype(int)
    p = build_model().fit(X, y).predict_proba(X)[:, 1]
    assert len(p) == len(X)
    assert ((p >= 0) & (p <= 1)).all()