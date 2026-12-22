"""Build docs/index.html, an interactive page that runs the fitted model in the browser.

    python -m explainer.build

The page contains the model's coefficients and the saved backtest results, and no
individual loads. tests/test_explainer.py checks its prices against the Python model.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.interpolate import PPoly

from eda.audit import load as load_audit, quote_signal_by_month
from src.data import EQUIPMENT, ROOT, corrupted_labels, load_train, load_validation
from src.predict import train_final
from src.structural import MILES_PER_DEGREE, StructuralModel

TEMPLATE = ROOT / "explainer" / "template.html"
PAGE = ROOT / "docs" / "index.html"


def curve(transformer, coefficients: np.ndarray) -> dict:
    """A fitted spline as cubic pieces: value = c0*t^3 + c1*t^2 + c2*t + c3, t measured from the piece's start."""
    spline = transformer.bsplines_[0]
    # include_bias=False leaves out the last basis function, so its coefficient is zero.
    weights = np.append(coefficients, 0.0)
    combined = type(spline)(spline.t, spline.c[:, : len(weights)] @ weights, spline.k)
    pieces = PPoly.from_spline(combined)
    low, high = spline.t[spline.k], spline.t[-spline.k - 1]
    keep = (pieces.x[:-1] >= low) & (pieces.x[:-1] < high)
    return {"starts": pieces.x[:-1][keep].tolist(), "end": float(high), "pieces": pieces.c[:, keep].T.tolist()}


def regional_level(model: StructuralModel, reach: float = 250.0, step: float = 0.6) -> dict:
    """The city effect the model would give a new city at each point of a grid.

    Each cell is [column, row, effect x 10,000, closeness x 100]. Closeness falls from 100 at a
    city to 0 at `reach` miles from the nearest one. Points further away are left out.
    """
    cities = model.coordinates[["lat", "lon"]].to_numpy()
    shrink = np.cos(np.radians(cities[:, 0].mean()))
    lat0, lon0, dlat = 24.5, -124.0, round(step * shrink, 4)
    rows, columns = np.meshgrid(np.arange(int(21.2 / dlat) + 1), np.arange(int(57.0 / step) + 1), indexing="ij")
    points = np.column_stack([lat0 + rows.ravel() * dlat, lon0 + columns.ravel() * step])
    gap = (points[:, None, :] - cities[None, :, :]) * MILES_PER_DEGREE
    gap[..., 1] *= shrink
    miles = np.hypot(gap[..., 0], gap[..., 1])
    covariance = model.city_spread**2 * np.exp(-miles / model.city_range)
    effect = covariance @ model._city_precision() @ model.city_effects().to_numpy()
    cells = [
        [int(column), int(row), round(level * 1e4), round(100 * (1 - away / reach))]
        for column, row, level, away in zip(columns.ravel(), rows.ravel(), effect, miles.min(axis=1))
        if away < reach
    ]
    return {"lon0": lon0, "lat0": lat0, "dlon": step, "dlat": dlat, "cells": cells}


def model_payload(model: StructuralModel, market: pd.DataFrame) -> dict:
    train, validation = load_train(), load_validation()
    c = model.coefficients
    cities = model.coordinates.index
    size = len(cities)

    def by_lane(series: pd.Series, scale: float = 1.0) -> list[list[int]]:
        table = np.zeros((size, size), dtype=int)
        for (pickup, delivery), value in series.items():
            table[cities.get_loc(pickup), cities.get_loc(delivery)] = round(value * scale)
        return table.tolist()

    lane_effect = model._lane_effect.copy()
    lane_effect.index = pd.MultiIndex.from_tuples([tuple(lane.split(" > ")) for lane in lane_effect.index])
    lanes = pd.concat([train, validation]).groupby(["pickup", "delivery"])
    known = set(train["pickup"]) | set(train["delivery"])
    return {
        "offset": float(model._offset),
        "equipment_names": EQUIPMENT,
        "equipment": [c[f"equipment_{i}"] for i in range(3)],
        "ramp": [[c[f"ramp1_{i}"], c[f"ramp2_{i}"]] for i in range(3)],
        "distance_curve": curve(model._distance, c.filter(regex=r"^distance_\d").to_numpy()),
        "weight_curve": curve(model._weight, c.filter(regex=r"^weight_\d").to_numpy()),
        **{name: float(c[name]) for name in model.time_terms},
        "market_day": market["market_day"].round(6).tolist(),
        "shift_day": market["market_shift"].round(6).tolist(),
        "cities": [
            {"name": name, "lat": float(row.lat), "lon": float(row.lon), "effect": float(effect), "known": name in known}
            for (name, row), effect in zip(model.coordinates.iterrows(), model.city_effects())
        ],
        "region": regional_level(model),
        "lane_effect_1e6": by_lane(lane_effect, 1e6),
        "lane_loads": by_lane(train.groupby(["pickup", "delivery"]).size()),
        "lane_miles": by_lane(lanes["distance"].median()),
    }


def findings_payload() -> dict:
    train, validation = load_train(), load_validation()
    known = set(train["pickup"]) | set(train["delivery"])
    results = ROOT / "results"
    backtest = pd.read_csv(results / "backtest.csv")
    expected = pd.read_csv(results / "expected_score.csv")
    new_cities = pd.read_csv(results / "new_cities.csv")
    mape = backtest.pivot(index="model", columns="first_test_month", values="mape")
    return {
        "train_loads": len(train),
        "validation_loads": len(validation),
        "corrupted": int(corrupted_labels(train).sum()),
        "negative_weight": [int((frame["weight"] < 0).sum()) for frame in (train, validation)],
        "missing_weight": [int(frame["weight"].isna().sum()) for frame in (train, validation)],
        "missing_index": [int(frame["market_index"].isna().sum()) for frame in (train, validation)],
        "new_city_loads": int((~validation["pickup"].isin(known) | ~validation["delivery"].isin(known)).sum()),
        "quote_signal": quote_signal_by_month(*load_audit())["corr"].round(3).tolist(),
        "mape": {name: row.round(4).tolist() for name, row in mape.iterrows()},
        "mape_all_rows": float(backtest[backtest["model"] == "Structural"]["mape_all_rows"].mean()),
        "expected": expected.round(3).to_numpy().tolist(),
        "new_cities": new_cities.groupby("method")["mape"].mean().round(4).to_dict(),
    }


def build() -> str:
    model, market = train_final()
    data = json.dumps({"model": model_payload(model, market), "findings": findings_payload()}, separators=(",", ":"))
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)


if __name__ == "__main__":
    PAGE.write_text(build(), encoding="utf-8")
    print(f"{PAGE.relative_to(ROOT)} written ({PAGE.stat().st_size / 1024:.0f} KB)")
