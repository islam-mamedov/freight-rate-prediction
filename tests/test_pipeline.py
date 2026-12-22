"""Checks that the cleaning, the model and the output files behave as described.

    python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src.backtest import split
from src.data import EQUIPMENT, city_coordinates, corrupted_labels, daily_market, load_train, load_validation, prepare
from src.predict import predict_december, predict_validation, train_final
from src.structural import StructuralModel


@pytest.fixture(scope="module")
def raw():
    return load_train(), load_validation()


@pytest.fixture(scope="module")
def prepared(raw):
    market = daily_market(*raw)
    return prepare(raw[0], market), prepare(raw[1], market), market


@pytest.fixture(scope="module")
def final():
    return train_final()


# -- cleaning -----------------------------------------------------------------------
def test_cleaning_leaves_no_gaps_or_negative_weights(prepared):
    for frame in prepared[:2]:
        assert (frame["weight"] > 0).all()
        numeric = frame.select_dtypes("number")
        assert np.isfinite(numeric.to_numpy()).all()


def test_quote_signal_never_reaches_the_model(prepared):
    assert "quote_signal" not in prepared[0] and "quote_signal" not in prepared[1]


def test_corrupted_labels_match_the_audit(raw):
    assert corrupted_labels(raw[0]).sum() == 677


def test_ramp_only_rises_in_quarter_end_months(prepared):
    for frame in prepared[:2]:
        inside = frame["date"].dt.month.isin([3, 6, 9, 12])
        assert (frame.loc[~inside, "ramp"] == 0).all()
        assert frame.loc[inside, "ramp"].between(0, 1, inclusive="right").all()
    assert prepared[1].loc[prepared[1]["date"] == "2025-12-31", "ramp"].eq(1).all()


def test_market_shifts_are_the_three_found_in_the_audit(prepared):
    moves = prepared[2]["market_shift"].diff()
    assert [f"{day:%m-%d}" for day in moves[moves.abs() > 0].index] == ["04-16", "07-25", "10-03"]


# -- backtest honesty ---------------------------------------------------------------
def test_backtest_never_trains_on_the_test_period(prepared):
    train, test = split(prepared[0], 7)
    assert train["date"].max() < test["date"].min()
    assert not set(train["load_id"]) & set(test["load_id"])


def test_changing_test_prices_does_not_change_training_data(prepared):
    frame = prepared[0].copy()
    before, _ = split(frame, 7)
    frame.loc[frame["date"] >= "2025-07-01", ["posted_rate", "log_rate"]] = [1.0, 0.0]
    after, _ = split(frame, 7)
    pd.testing.assert_frame_equal(before, after)


# -- model --------------------------------------------------------------------------
def test_lane_shortcut_equals_solving_the_full_system(raw, prepared):
    """The fit eliminates lanes algebraically. Check it against the brute-force solution."""
    frame = prepared[0].iloc[::40].reset_index(drop=True)
    model = StructuralModel(city_coordinates(*raw)).fit(frame)
    smooth, _ = model._smooth_terms(frame)
    lanes = pd.get_dummies(frame["lane"]).to_numpy(float)
    X = np.hstack([smooth, model._city_terms(frame), lanes])
    k, c = smooth.shape[1], len(model.coordinates)
    penalty = np.zeros((X.shape[1],) * 2)
    penalty[:k, :k] = np.eye(k) * 1e-4
    penalty[k : k + c, k : k + c] = model.noise**2 * model._city_precision()
    penalty[k + c :, k + c :] = np.eye(lanes.shape[1]) * model.noise**2 / model.lane_spread**2
    y = frame["log_rate"].to_numpy()
    direct = X @ np.linalg.solve(X.T @ X + penalty, X.T @ (y - y.mean())) + y.mean()
    np.testing.assert_allclose(model.predict(frame), direct, atol=1e-6)


def test_unseen_lane_and_city_get_sensible_effects(final):
    model, _ = final
    effects = model.city_effects()
    assert "Chicago > Laredo" not in model._lane_effect.index
    texas = effects[["Houston", "San Antonio", "Corpus Christi", "Austin"]]
    assert texas.min() - 0.02 < effects["Laredo"] < texas.max() + 0.02  # new city, priced like its neighbours


# -- output files -------------------------------------------------------------------
def test_validation_predictions_are_complete_and_plausible(final, raw):
    out = predict_validation(*final)
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert set(out["load_id"]) == set(raw[1]["load_id"]) and len(out) == 12_000
    per_mile = out.set_index("load_id")["predicted_rate"] / raw[1].set_index("load_id")["distance"]
    clean = raw[0][~corrupted_labels(raw[0])]
    low, high = (clean["posted_rate"] / clean["distance"]).quantile([0, 1])
    assert per_mile.between(low * 0.9, high * 1.1).all()


def test_predictions_ignore_row_order(final, raw):
    model, market = final
    frame = prepare(raw[1], market)
    shuffled = frame.sample(frac=1, random_state=1)
    np.testing.assert_allclose(model.predict(frame.loc[shuffled.index]), model.predict(shuffled))


def test_december_file_keeps_its_layout(final):
    out = predict_december(*final)
    assert list(out.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert len(out) == 31 and out["predicted_rate"].gt(0).all()
    assert set(out["equipment"]) <= set(EQUIPMENT)
