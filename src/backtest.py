"""Backtests that copy the real task: train on the past, predict the next two months.

    python -m src.backtest

Writes results/backtest.csv (one row per model and split), results/new_cities.csv
and prints the tables used in the report. Takes well under a minute.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .data import ROOT, city_coordinates, corrupted_labels, daily_market, load_train, load_validation, prepare
from .models import CANDIDATES
from .structural import StructuralModel

RESULTS = ROOT / "results"
FIRST_TEST_MONTHS = (4, 5, 6, 7, 8, 9)  # train on everything earlier, test on this month and the next
WORKERS = max(1, min(5, (os.cpu_count() or 2) // 2))


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    train, validation = load_train(), load_validation()
    market = daily_market(train, validation)
    return prepare(train, market, keep_quote_signal=True), city_coordinates(train, validation)


def split(frame: pd.DataFrame, first_test_month: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(2025, first_test_month, 1)
    end = start + pd.DateOffset(months=2)
    train = frame[frame["date"] < start]
    test = frame[(frame["date"] >= start) & (frame["date"] < end)].copy()
    test["corrupted"] = corrupted_labels(test)  # used only to report scores with and without them
    return train[~corrupted_labels(train)], test


def split_name(first_test_month: int) -> str:
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
    return f"Jan-{names[first_test_month - 2]} -> {names[first_test_month - 1]}-{names[first_test_month]}"


def score(test: pd.DataFrame, predicted_log: np.ndarray) -> dict[str, float]:
    actual, predicted = test["posted_rate"].to_numpy(), np.exp(predicted_log)
    error = predicted - actual
    relative = np.abs(error) / actual
    clean = ~test["corrupted"].to_numpy()
    log_error = predicted_log - test["log_rate"].to_numpy()
    second = (test["date"].dt.month == test["date"].dt.month.max()).to_numpy()
    return {
        "mape": relative[clean].mean() * 100,
        "median_ape": np.median(relative[clean]) * 100,
        "mae": np.abs(error[clean]).mean(),
        "rmse": np.sqrt((error[clean] ** 2).mean()),
        "bias": log_error[clean].mean() * 100,
        "bias_month_1": log_error[clean & ~second].mean() * 100,
        "bias_month_2": log_error[clean & second].mean() * 100,
        "mape_all_rows": relative.mean() * 100,
        "mae_all_rows": np.abs(error).mean(),
        "rmse_all_rows": np.sqrt((error**2).mean()),
    }


# -- worker processes load the data once each -----------------------------------------
_STATE: dict = {}


def _start_worker() -> None:
    _STATE["frame"], _STATE["coordinates"] = load_all()


def _run_candidate(job: tuple[str, int]) -> dict:
    name, month = job
    train, test = split(_STATE["frame"], month)
    predicted = CANDIDATES[name](train, test, _STATE["coordinates"])
    return {"model": name, "split": split_name(month), "first_test_month": month, **score(test, predicted)}


def _run_new_cities(group: int, groups: int = 8) -> list[dict]:
    """Hide 8 of the 64 cities completely, then price the loads that touch one of them."""
    frame, coordinates = _STATE["frame"], _STATE["coordinates"]
    frame = frame[~corrupted_labels(frame)]
    cities = np.random.RandomState(0).permutation(sorted(frame["pickup"].unique()))
    hidden = cities[group::groups]
    touches = frame["pickup"].isin(hidden).astype(int) + frame["delivery"].isin(hidden).astype(int)
    train, test = frame[touches == 0], frame[touches == 1]

    model = StructuralModel(coordinates).fit(train)
    from_neighbours = model.predict(test)
    # Swap each hidden city's estimated effect for the average of the known cities.
    effects = model.city_effects()
    hidden_end = test["pickup"].where(test["pickup"].isin(hidden), test["delivery"])
    at_average = from_neighbours - hidden_end.map(effects).to_numpy() + effects[np.setdiff1d(cities, hidden)].mean()
    no_effects = StructuralModel(coordinates, city_spread=1e-5).fit(train).predict(test)

    rows = []
    for label, predicted in (
        ("No city effects at all", no_effects),
        ("Hidden city priced at the average city", at_average),
        ("Hidden city priced from neighbours", from_neighbours),
    ):
        error = np.abs(np.exp(predicted - test["log_rate"]) - 1) * 100
        rows.append({"method": label, "group": group, "hidden_cities": ", ".join(sorted(hidden)), "loads": len(test), "mape": error.mean()})
    return rows


def main() -> None:
    jobs = [(name, month) for name in CANDIDATES for month in FIRST_TEST_MONTHS]
    jobs.sort(key=lambda job: "Boost" not in job[0] and "GBM" not in job[0])  # slow ones first
    with ProcessPoolExecutor(WORKERS, initializer=_start_worker) as pool:
        scores = pool.map(_run_candidate, jobs)
        new_cities = pool.map(_run_new_cities, range(8))
        results = pd.DataFrame(scores)
        cities = pd.DataFrame([row for rows in new_cities for row in rows])

    RESULTS.mkdir(exist_ok=True)
    results = results.sort_values(["model", "first_test_month"]).reset_index(drop=True)
    results.round(4).to_csv(RESULTS / "backtest.csv", index=False)
    cities.round(4).to_csv(RESULTS / "new_cities.csv", index=False)

    pd.set_option("display.width", 220)
    order, columns = list(CANDIDATES), [split_name(month) for month in FIRST_TEST_MONTHS]
    table = results.pivot(index="model", columns="split", values="mape").loc[order, columns]
    table["average"] = table.mean(axis=1)
    print("Error on correctly labelled loads (MAPE, %)\n" + table.round(2).to_string())
    metrics = ["mape", "median_ape", "mae", "rmse", "bias", "mape_all_rows", "mae_all_rows", "rmse_all_rows"]
    print("\nAll metrics, averaged over the six splits\n" + results.groupby("model")[metrics].mean().loc[order].round(2).to_string())
    bias = results[results["model"] == "Structural"].set_index("split")[["bias_month_1", "bias_month_2"]]
    print("\nStructural model: average over/under-pricing by test month (%)\n" + bias.round(2).to_string())
    print("\nLoads touching a city hidden from training (MAPE, %)\n" + cities.groupby("method")["mape"].agg(["mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
