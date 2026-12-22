"""The final model: a structural regression on log(posted_rate).

    log(rate) = equipment level + curve(distance) + curve(weight)
              + city effect(pickup) + city effect(delivery) + lane effect
              + market index (stronger on long hauls) + market shifts + steady trend
              + quarter-end ramp for each equipment type

It is one penalised least-squares fit, solved exactly:

* City effects share information with their neighbours (a spatial prior), so a city
  that never appears in training gets the level of the area around it.
* Lane effects are shrunk towards zero, so a lane with 3 loads moves less than one
  with 30, and an unseen lane gets exactly zero.
* Everything else is close to unpenalised.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

MILES_PER_DEGREE = 69.0


@dataclass
class StructuralModel:
    coordinates: pd.DataFrame  # one row per city, including cities to be predicted
    time_terms: tuple[str, ...] = ("market_index", "market_by_distance", "market_shift", "years")
    # Doubling or halving the next four settings moves the backtest error by 0.03 points at most.
    noise: float = 0.0141  # spread of a single load's log(rate) around the model
    lane_spread: float = 0.0105  # typical size of a lane effect
    city_spread: float = 0.022  # typical size of a city effect
    city_range: float = 800.0  # miles over which city effects stay similar
    ramp_powers: tuple[int, ...] = (1, 2)
    coefficients: pd.Series = field(init=False, repr=False)

    # -- design -----------------------------------------------------------------
    def _smooth_terms(self, frame: pd.DataFrame, fit: bool = False) -> tuple[np.ndarray, list[str]]:
        if fit:
            self._distance = SplineTransformer(n_knots=10, extrapolation="linear", include_bias=False).fit(frame[["log_distance"]])
            self._weight = SplineTransformer(n_knots=7, extrapolation="linear", include_bias=False).fit(frame[["weight"]])
        distance = self._distance.transform(frame[["log_distance"]])
        weight = self._weight.transform(frame[["weight"]])
        equipment = np.eye(3)[frame["equipment_code"].to_numpy()]
        ramp = [equipment * (frame["ramp"].to_numpy()[:, None] ** power) for power in self.ramp_powers]
        blocks = [equipment, distance, weight, frame[["weight_missing", *self.time_terms]].to_numpy(float), *ramp]
        names = (
            [f"equipment_{i}" for i in range(3)]
            + [f"distance_{i}" for i in range(distance.shape[1])]
            + [f"weight_{i}" for i in range(weight.shape[1])]
            + ["weight_missing", *self.time_terms]
            + [f"ramp{power}_{i}" for power in self.ramp_powers for i in range(3)]
        )
        return np.hstack(blocks), names

    def _city_terms(self, frame: pd.DataFrame) -> np.ndarray:
        index = pd.Index(self.coordinates.index)
        out = np.zeros((len(frame), len(index)))
        rows = np.arange(len(frame))
        for end in ("pickup", "delivery"):
            out[rows, index.get_indexer(frame[end])] += 1.0
        return out

    def _city_precision(self) -> np.ndarray:
        lat, lon = self.coordinates["lat"].to_numpy(), self.coordinates["lon"].to_numpy()
        north = (lat[:, None] - lat[None, :]) * MILES_PER_DEGREE
        east = (lon[:, None] - lon[None, :]) * MILES_PER_DEGREE * np.cos(np.radians(lat.mean()))
        covariance = self.city_spread**2 * np.exp(-np.hypot(north, east) / self.city_range)
        covariance[np.diag_indices_from(covariance)] += 1e-8
        return np.linalg.inv(covariance)

    # -- fit / predict ----------------------------------------------------------
    def fit(self, frame: pd.DataFrame, target: str = "log_rate") -> "StructuralModel":
        y = frame[target].to_numpy()
        self._offset = y.mean()
        y = y - self._offset

        smooth, names = self._smooth_terms(frame, fit=True)
        X = np.hstack([smooth, self._city_terms(frame)])
        k = smooth.shape[1]
        penalty = np.zeros((X.shape[1], X.shape[1]))
        penalty[np.arange(k), np.arange(k)] = 1e-4
        penalty[k:, k:] = self.noise**2 * self._city_precision()

        # Lanes enter as one shrunken effect each. Their block of the normal equations is
        # diagonal, so they can be eliminated exactly instead of solving for 4,000 columns.
        lane, self._lanes = pd.factorize(frame["lane"])
        count = np.bincount(lane)
        shrink = 1.0 / (count + self.noise**2 / self.lane_spread**2)
        lane_X = np.zeros((len(count), X.shape[1]))
        for j in range(X.shape[1]):
            lane_X[:, j] = np.bincount(lane, weights=X[:, j], minlength=len(count))
        lane_y = np.bincount(lane, weights=y, minlength=len(count))

        A = X.T @ X + penalty - lane_X.T @ (lane_X * shrink[:, None])
        b = X.T @ y - lane_X.T @ (lane_y * shrink)
        beta = np.linalg.solve(A, b)

        self._beta_smooth, self._beta_city = beta[:k], beta[k:]
        self._lane_effect = pd.Series(shrink * (lane_y - lane_X @ beta), index=self._lanes)
        self.coefficients = pd.Series(self._beta_smooth, index=names)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted log(rate)."""
        smooth, _ = self._smooth_terms(frame)
        lane = frame["lane"].map(self._lane_effect).fillna(0.0).to_numpy()
        return self._offset + smooth @ self._beta_smooth + self._city_terms(frame) @ self._beta_city + lane

    def city_effects(self) -> pd.Series:
        return pd.Series(self._beta_city, index=self.coordinates.index)
