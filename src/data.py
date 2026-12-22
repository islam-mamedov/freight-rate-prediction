"""Loading, cleaning and feature preparation.

All cleaning rules come from the audit in docs/01_audit_and_plan.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
QUARTER_END_MONTHS = (3, 6, 9, 12)
START = pd.Timestamp("2025-01-01")

# A normal load is priced within about +/-20% of similar loads. Corrupted labels
# are below 0.5x or above 2x, with nothing in between, so any cut-off in the gap works.
LABEL_RATIO_LIMITS = (0.7, 1.4)

# A normal day-to-day move in the de-cycled market index is below 0.01. The three
# sudden shifts in 2025 are 0.11 to 0.17.
SHIFT_THRESHOLD = 0.05


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    return pd.read_csv(DATA / "validation.csv", parse_dates=["date"])


def corrupted_labels(frame: pd.DataFrame) -> pd.Series:
    """True where posted_rate is far from the median of similar loads.

    Similar means same equipment, same month and same distance band. Only the rows
    passed in are used, so a backtest never sees prices from its test period.
    """
    per_mile = frame["posted_rate"] / frame["distance"]
    band = pd.qcut(frame["distance"], 20)
    typical = per_mile.groupby([band, frame["equipment"], frame["date"].dt.month], observed=True).transform("median")
    return ~(per_mile / typical).between(*LABEL_RATIO_LIMITS)


def daily_market(*frames: pd.DataFrame) -> pd.DataFrame:
    """Market-wide daily series built from the market_index column (never from prices).

    Returns one row per date:
      market_day    average index that day (used to fill missing values)
      market_shift  running total of sudden shifts in the index, 0 before the first
    """
    both = pd.concat([frame[["date", "market_index"]] for frame in frames])
    day = both.groupby("date")["market_index"].mean().asfreq("D")

    # Remove the fixed weekly cycle, then keep only day-to-day moves too big to be drift.
    weekday = day.index.dayofweek
    cycle = (day - day.rolling(7, center=True).mean()).groupby(weekday).median()
    moves = (day - cycle.reindex(weekday).to_numpy()).diff()
    shift = moves.where(moves.abs() > SHIFT_THRESHOLD, 0.0).fillna(0.0).cumsum()
    return pd.DataFrame({"market_day": day, "market_shift": shift})


def prepare(frame: pd.DataFrame, market: pd.DataFrame, keep_quote_signal: bool = False) -> pd.DataFrame:
    """Clean the raw columns and add model features.

    quote_signal is dropped: it reverses direction between months and is noise in
    November and December. Only the backtest keeps it, to show what it does to a
    model that trusts it.
    """
    out = frame.copy()
    if not keep_quote_signal:
        out = out.drop(columns=["quote_signal"], errors="ignore")

    out["weight_missing"] = out["weight"].isna().astype(float)
    out["weight"] = out["weight"].abs().fillna(31_500.0)  # negative weights are sign errors

    out = out.join(market, on="date")
    out["market_index"] = out["market_index"].fillna(out["market_day"])

    out["log_distance"] = np.log(out["distance"])
    out["equipment_code"] = out["equipment"].map({name: code for code, name in enumerate(EQUIPMENT)}).astype(int)
    # Long hauls react more to the market than short ones (centred at ~900 miles, index 1.0).
    out["market_by_distance"] = (out["market_index"] - 1.0) * (out["log_distance"] - 6.8)
    out["lane"] = out["pickup"] + " > " + out["delivery"]

    out["years"] = (out["date"] - START).dt.days / 365.0
    progress = out["date"].dt.day / out["date"].dt.days_in_month
    out["quarter_end"] = out["date"].dt.month.isin(QUARTER_END_MONTHS).astype(float)
    out["ramp"] = out["quarter_end"] * progress  # climbs to 1 through Mar, Jun, Sep, Dec; otherwise 0

    if "posted_rate" in out:
        out["log_rate"] = np.log(out["posted_rate"])
    return out


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One latitude/longitude per city, from both ends of every load."""
    parts = []
    for frame in frames:
        for end in ("pickup", "delivery"):
            part = frame[[end, f"{end}_lat", f"{end}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city").sort_index()
