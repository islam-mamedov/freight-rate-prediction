"""Stress tests for the three things November and December labels cannot confirm.

    python -m src.stress

1. The quarter-end ramp: does a ramp learned from earlier quarters price the next one?
2. The steady trend: how stable is its slope as more months are added?
3. Market shifts: does the effect learned from one shift price the next one?

It then shows how far the final predictions would move if each assumption were wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import FIRST_TEST_MONTHS, RESULTS, load_all, split, split_name
from .data import EQUIPMENT, corrupted_labels, daily_market, load_train, load_validation, prepare
from .structural import StructuralModel


def ramp_check(frame: pd.DataFrame, coordinates: pd.DataFrame) -> pd.DataFrame:
    """Last ten days of June and September, priced with and without a learned ramp."""
    rows = []
    for month, learned_from in ((6, "March"), (9, "March and June")):
        train, _ = split(frame, month)
        test = frame[(frame["date"].dt.month == month) & (frame["date"].dt.day > 20)]
        test = test[~corrupted_labels(frame)[test.index]]
        for label, powers in (("with ramp", (1, 2)), ("without ramp", ())):
            model = StructuralModel(coordinates, ramp_powers=powers).fit(train)
            error = pd.Series(model.predict(test) - test["log_rate"], index=test.index) * 100
            row = {"test": f"{month:02d}-21 to month end", "ramp learned from": learned_from, "model": label}
            rows.append(row | {name: error[test["equipment"] == name].mean() for name in EQUIPMENT})
    return pd.DataFrame(rows)


def coefficient_check(frame: pd.DataFrame, coordinates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month in (*FIRST_TEST_MONTHS, 11):
        train = frame[frame["date"] < pd.Timestamp(2025, month, 1)]
        model = StructuralModel(coordinates).fit(train[~corrupted_labels(train)])
        c = model.coefficients
        ramp_end = [100 * (c[f"ramp1_{i}"] + c[f"ramp2_{i}"]) for i in range(3)]
        rows.append({
            "trained through": f"{pd.Timestamp(2025, month, 1) - pd.DateOffset(days=1):%b}",
            "index +0.10 (%)": 10 * c["market_index"],
            "trend per month (%)": 100 * c["years"] / 12,
            "shift of +0.10 (%)": 10 * c["market_shift"] if train["market_shift"].any() else np.nan,
            **{f"ramp end {name} (%)": value for name, value in zip(EQUIPMENT, ramp_end)},
        })
    return pd.DataFrame(rows)


def noise_floor(frame: pd.DataFrame, coordinates: pd.DataFrame) -> tuple[float, float]:
    """Error left if the model were exactly right: load noise plus imperfectly known lanes."""
    train, test = split(frame, 9)
    model = StructuralModel(coordinates).fit(train)
    loads = train.groupby("lane").size()
    parameters = (loads / (loads + model.noise**2 / model.lane_spread**2)).sum() + 100
    residual = train["log_rate"] - model.predict(train)
    noise = np.sqrt((residual**2).sum() / (len(train) - parameters))
    n = test["lane"].map(loads).fillna(0)
    total = np.sqrt(noise**2 + 1 / (1 / model.lane_spread**2 + n / noise**2))
    return noise * 100, float((total * np.sqrt(2 / np.pi)).mean() * 100)


def prediction_sensitivity(frame: pd.DataFrame, coordinates: pd.DataFrame, noise: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shift in the average prediction, and the score to expect, if an assumption is wrong."""
    validation = prepare(load_validation(), daily_market(load_train(), load_validation()))
    train = frame[~corrupted_labels(frame)]
    model = StructuralModel(coordinates).fit(train)
    base = model.predict(validation)
    october = validation.assign(years=np.minimum(validation["years"], train["years"].max()))
    no_shift = StructuralModel(coordinates, time_terms=("market_index", "market_by_distance", "years")).fit(train)
    changes = {
        "December has no quarter-end ramp": model.predict(validation.assign(ramp=0.0)) - base,
        "Trend stops on October 31": model.predict(october) - base,
        "Market shifts left out of the model": no_shift.predict(validation) - base,
    }
    changes["No December ramp and trend stops"] = model.predict(october.assign(ramp=0.0)) - base

    # Expected score: draw true rates around each scenario, using the measured noise per
    # load plus the uncertainty of each lane effect (larger for lanes with few loads).
    loads = validation["lane"].map(train.groupby("lane").size()).fillna(0).to_numpy()
    spread = np.sqrt(noise**2 + 1 / (1 / model.lane_spread**2 + loads / noise**2))
    random = np.random.RandomState(0).normal(size=(200, len(validation))) * spread
    month = validation["date"].dt.month
    november = (month == 11).to_numpy()
    scores = []
    for name, change in {"The model's assumptions hold": np.zeros(len(validation)), **changes}.items():
        if name.startswith("Market"):
            continue  # a modelling choice, not a possible future
        error = np.abs(np.exp(-(np.asarray(change) + random)) - 1) * 100
        scores.append({"if the truth is": name, "overall": error.mean(), "Nov": error[:, november].mean(), "Dec": error[:, ~november].mean()})
    late = (month == 12) & (validation["date"].dt.day > 20)
    moves = pd.DataFrame([
        {"if instead": name, "Nov (%)": change[month == 11].mean() * 100, "Dec (%)": change[month == 12].mean() * 100, "Dec 21-31 (%)": change[late].mean() * 100}
        for name, change in changes.items()
    ])
    return moves, pd.DataFrame(scores)


def main() -> None:
    pd.set_option("display.width", 220)
    frame, coordinates = load_all()
    ramp, coefficients = ramp_check(frame, coordinates), coefficient_check(frame, coordinates)
    noise, floor = noise_floor(frame, coordinates)
    sensitivity, scores = prediction_sensitivity(frame, coordinates, noise / 100)
    RESULTS.mkdir(exist_ok=True)
    for name, table in (("ramp_check", ramp), ("coefficients", coefficients), ("sensitivity", sensitivity), ("expected_score", scores)):
        table.round(3).to_csv(RESULTS / f"{name}.csv", index=False)
    print("1. Average over/under-pricing (%) at the end of a quarter the model has not seen\n" + ramp.round(2).to_string(index=False))
    print("\n2-3. Fitted effects as months are added\n" + coefficients.round(2).to_string(index=False))
    print(f"\nRandom noise per load: {noise:.2f}%. Best achievable MAPE on {split_name(9)}: about {floor:.2f}%")
    print("\nHow far the average prediction moves if an assumption is wrong\n" + sensitivity.round(2).to_string(index=False))
    print("\nExpected Nov-Dec score on correct labels (simulated MAPE, %)\n" + scores.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
