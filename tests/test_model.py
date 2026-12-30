"""Automated tests for LendWise."""

import numpy as np

from src.baseline import load_splits, build_model


def test_data_splits():
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    # Check total number of applications
    assert len(X_train) + len(X_val) + len(X_test) == 307511

    # Check that data splits do not overlap
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)

    # Check features and labels have matching lengths
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)


def test_model_probabilities():
    X_train, X_val, _, y_train, _, _ = load_splits()

    # Use a small sample to make the test faster
    X_small = X_train.sample(n=1000, random_state=42)
    y_small = y_train.loc[X_small.index]

    model = build_model(X_small)
    model.fit(X_small, y_small)

    probabilities = model.predict_proba(X_val.head(100))

    # Check probability output
    assert probabilities.shape == (100, 2)

    # Probabilities must be between 0 and 1
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    # Each row's probabilities must add up to 1
    assert np.allclose(probabilities.sum(axis=1), 1)
