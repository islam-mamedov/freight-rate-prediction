"""Every candidate that the backtest compares, behind one interface.

Each candidate is a function (train, test, coordinates) -> predicted log(rate) for test.
`train` holds only rows from before the test period, with corrupted labels removed.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from .structural import StructuralModel

THREADS = 2
SEED = 0

LOAD = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "equipment_code", "market_index"]
CALENDAR = ["month", "day_of_year", "weekday"]
TIME = ["years", "market_shift", "quarter_end", "ramp"]


def _with_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    date = frame["date"].dt
    return frame.assign(month=date.month, day_of_year=date.dayofyear, weekday=date.dayofweek)


def _lightgbm(**overrides) -> LGBMRegressor:
    settings = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, random_state=SEED, n_jobs=THREADS, verbose=-1)
    return LGBMRegressor(**{**settings, **overrides})


def _catboost(**overrides) -> CatBoostRegressor:
    settings = dict(iterations=600, learning_rate=0.08, depth=7, random_seed=SEED, thread_count=THREADS, verbose=False, allow_writing_files=False)
    return CatBoostRegressor(**{**settings, **overrides})


# -- baselines ----------------------------------------------------------------------
def simple_median(train, test, coordinates):
    """Median rate per mile for the same equipment and distance band."""
    edges = np.quantile(train["distance"], np.linspace(0, 1, 21))[1:-1]
    key = lambda frame: pd.MultiIndex.from_arrays([np.digitize(frame["distance"], edges), frame["equipment_code"]])
    per_mile = (train["log_rate"] - train["log_distance"]).groupby(key(train)).median()
    return per_mile.reindex(key(test)).to_numpy() + test["log_distance"].to_numpy()


def boosting_with_quote_signal(train, test, coordinates):
    features = LOAD + CALENDAR + ["quote_signal"]
    return _lightgbm().fit(_with_calendar(train)[features], train["log_rate"]).predict(_with_calendar(test)[features])


def lightgbm_direct(train, test, coordinates):
    features = LOAD + TIME
    return _lightgbm().fit(train[features], train["log_rate"]).predict(test[features])


def catboost_direct(train, test, coordinates):
    features = LOAD + TIME
    return _catboost().fit(train[features], train["log_rate"]).predict(test[features])


# -- structural model, alone and with a boosting stage on what it leaves over ---------
def structural_without_shift(train, test, coordinates):
    return StructuralModel(coordinates, time_terms=("market_index", "market_by_distance", "years")).fit(train).predict(test)


def structural(train, test, coordinates):
    return StructuralModel(coordinates).fit(train).predict(test)


def _plus_boosting(make_model: Callable, train, test, coordinates):
    first = StructuralModel(coordinates).fit(train)
    left_over = train["log_rate"] - first.predict(train)
    features = LOAD + ["ramp"]
    return first.predict(test) + make_model().fit(train[features], left_over).predict(test[features])


def structural_plus_lightgbm(train, test, coordinates):
    make = lambda: _lightgbm(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=200)
    return _plus_boosting(make, train, test, coordinates)


def structural_plus_catboost(train, test, coordinates):
    make = lambda: _catboost(iterations=200, learning_rate=0.03, depth=4)
    return _plus_boosting(make, train, test, coordinates)


CANDIDATES: dict[str, Callable] = {
    "Median rate per mile": simple_median,
    "LightGBM + quote_signal": boosting_with_quote_signal,
    "LightGBM": lightgbm_direct,
    "CatBoost": catboost_direct,
    "Structural, no market shifts": structural_without_shift,
    "Structural": structural,
    "Structural + LightGBM": structural_plus_lightgbm,
    "Structural + CatBoost": structural_plus_catboost,
}
