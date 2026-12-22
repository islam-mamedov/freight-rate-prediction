"""Data audit for the freight-rate assessment.

Run from the project root:

    python eda/audit.py

Prints every finding used in the report and writes three figures to
eda/figures/. Nothing here is used to make predictions; it only documents
why the modelling choices were made.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "eda" / "figures"

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --------------------------------------------------------------------------
# Loading and shared helpers
# --------------------------------------------------------------------------
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    train["rpm"] = train["posted_rate"] / train["distance"]  # rate per mile
    return train, valid


def flag_label_outliers(frame: pd.DataFrame) -> pd.Series:
    """True where posted_rate is far from the typical rate for similar loads.

    "Typical" is the median rate per mile of loads with the same equipment,
    month and distance band. Normal loads sit within about +/-20% of it;
    corrupted labels are below 0.5x or above 2x, with nothing in between.
    """
    band = pd.qcut(frame["distance"], 20)
    typical = frame.groupby([band, "equipment", frame["date"].dt.month], observed=True)["rpm"].transform("median")
    ratio = frame["rpm"] / typical
    return ~ratio.between(0.7, 1.4)


def add_basic_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["weight_abs"] = out["weight"].abs()
    out["equipment_code"] = out["equipment"].map({name: i for i, name in enumerate(EQUIPMENT)})
    out["day_of_year"] = out["date"].dt.dayofyear
    out["day_of_week"] = out["date"].dt.dayofweek
    return out


BASE_FEATURES = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "equipment_code", "weight_abs", "market_index",
    "day_of_year", "day_of_week",
]


def mape(actual: pd.Series, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual) / actual) * 100)


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.corr(b, method="spearman"))


# --------------------------------------------------------------------------
# 1. Data quality
# --------------------------------------------------------------------------
def audit_quality(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    section("1. DATA QUALITY")
    for name, frame in (("train_test", train), ("validation", valid)):
        days = frame["date"].nunique()
        print(f"\n{name}: {len(frame):,} rows, {frame['date'].min():%Y-%m-%d} to {frame['date'].max():%Y-%m-%d} ({days} days, no gaps: "
              f"{days == (frame['date'].max() - frame['date'].min()).days + 1})")
        print(f"  duplicate load_id: {frame['load_id'].duplicated().sum()}   "
              f"duplicate rows ignoring id: {frame.drop(columns='load_id').duplicated().sum()}")
        print(f"  missing weight: {frame['weight'].isna().sum()} ({frame['weight'].isna().mean():.2%})   "
              f"missing market_index: {frame['market_index'].isna().sum()} ({frame['market_index'].isna().mean():.2%})")
        negative = frame["weight"] < 0
        print(f"  negative weight: {negative.sum()}  (median size {frame.loc[negative, 'weight'].abs().median():,.0f} lb "
              f"vs {frame.loc[frame['weight'] > 0, 'weight'].median():,.0f} lb for positive -> sign errors)")
        print(f"  weight at the 5,000 / 47,500 lb limits: {(frame['weight'].abs() == 5000).sum()} / {(frame['weight'].abs() == 47500).sum()}"
              f"   distance at the 70-mile floor: {(frame['distance'] == 70).sum()}")

    outlier = flag_label_outliers(train)
    band = pd.qcut(train["distance"], 20)
    typical = train.groupby([band, "equipment", train["date"].dt.month], observed=True)["rpm"].transform("median")
    ratio = train["rpm"] / typical
    edges = [0, 0.5, 0.7, 0.8, 1.2, 1.4, 2, 10]
    counts = pd.cut(ratio, edges).value_counts().sort_index()
    print("\nposted_rate compared with the typical rate for similar loads (ratio -> rows):")
    for interval, count in counts.items():
        print(f"  {str(interval):>12}: {count:>6,}")
    print(f"  -> {outlier.sum()} corrupted labels ({outlier.mean():.2%}): {int((ratio < 0.7).sum())} too low, {int((ratio > 1.4).sum())} too high, "
          f"spread evenly over the months {train.loc[outlier, 'date'].dt.month.value_counts().sort_index().tolist()}")


# --------------------------------------------------------------------------
# 2. How validation differs from training
# --------------------------------------------------------------------------
def audit_shift(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    section("2. HOW VALIDATION DIFFERS FROM TRAINING")
    new_cities = sorted(set(valid["pickup"]) - set(train["pickup"]))
    touches_new = valid["pickup"].isin(new_cities) | valid["delivery"].isin(new_cities)
    train_lanes = set(zip(train["pickup"], train["delivery"]))
    unseen_lane = pd.Series([lane not in train_lanes for lane in zip(valid["pickup"], valid["delivery"])])
    print(f"cities: {train['pickup'].nunique()} in training, {valid['pickup'].nunique()} in validation")
    print(f"new cities: {', '.join(new_cities)}")
    print(f"validation rows touching a new city: {touches_new.sum():,} ({touches_new.mean():.1%})")
    print(f"validation rows on a lane never seen in training: {unseen_lane.sum():,} ({unseen_lane.mean():.1%})")
    print(f"training covers {len(train_lanes):,} of {64 * 63:,} possible lanes between its 64 cities")
    print(f"market_index range: training {train['market_index'].min():.2f}-{train['market_index'].max():.2f}, "
          f"validation {valid['market_index'].min():.2f}-{valid['market_index'].max():.2f}")
    within = train.groupby("date")["market_index"].std().mean()
    between = train.groupby("date")["market_index"].mean().std()
    print(f"market_index is mostly a daily series: spread within a day {within:.3f}, between days {between:.3f}")


# --------------------------------------------------------------------------
# 3. quote_signal
# --------------------------------------------------------------------------
def quote_signal_by_month(train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Correlation of quote_signal with an estimated rate per mile, for all twelve months.

    November and December have no labels, so the rate per mile is estimated from lane,
    distance, equipment and weight, and the same measurement is used for every month.
    """
    features = ["distance", "equipment_code", "weight_abs", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    train_f, valid_f = add_basic_features(train), add_basic_features(valid)
    clean_f = train_f[~flag_label_outliers(train)]
    model = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(clean_f[features], np.log(clean_f["rpm"]))
    both = pd.concat([train_f, valid_f], ignore_index=True)
    both["estimated_rpm"] = model.predict(both[features])
    rows = []
    for month, group in both.groupby(both["date"].dt.month):
        rows.append({"month": month, "corr": spearman(group["quote_signal"], group["estimated_rpm"]),
                     "mean": group["quote_signal"].mean(), "std": group["quote_signal"].std()})
    return pd.DataFrame(rows)


def audit_quote_signal(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    section("3. QUOTE_SIGNAL IS UNSTABLE, AND IS NOISE IN THE VALIDATION PERIOD")
    clean = train[~flag_label_outliers(train)]

    print("Relationship with the actual rate per mile, month by month (training labels):")
    print("  month   corr    best linear fit                 left-over spread")
    for month, group in clean.groupby(clean["date"].dt.month):
        slope, intercept = np.polyfit(group["rpm"], group["quote_signal"], 1)
        spread = (group["quote_signal"] - (slope * group["rpm"] + intercept)).std()
        print(f"  {month:>5}  {spearman(group['quote_signal'], group['rpm']):+.2f}   "
              f"quote_signal = {slope:+.2f} x rate/mile {intercept:+.2f}     {spread:.3f}")

    monthly = quote_signal_by_month(train, valid)
    print("\nSame check without labels (quote_signal vs rate per mile estimated from lane, distance, equipment, weight):")
    print("  month   corr    quote_signal mean / std")
    for row in monthly.itertuples():
        tag = "  <- validation" if row.month >= 11 else ""
        print(f"  {row.month:>5}  {row.corr:+.2f}   {row.mean:.3f} / {row.std:.3f}{tag}")

    figure, axis = plt.subplots(figsize=(9.6, 4.4), dpi=160)
    colors = [BLUE if value >= 0 else ORANGE for value in monthly["corr"]]
    axis.bar(monthly["month"], monthly["corr"], width=0.62, color=colors)
    for row in monthly.itertuples():
        offset = 0.05 if row.corr >= 0 else -0.05
        axis.text(row.month, row.corr + offset, f"{row.corr:+.2f}", ha="center", va="bottom" if row.corr >= 0 else "top", fontsize=9, color=INK)
    axis.axhline(0, color=MUTED, linewidth=0.8)
    axis.axvspan(10.5, 12.5, color="#f2f2f2", zorder=0)
    axis.text(11.5, 1.13, "validation period", ha="center", fontsize=9, color=MUTED)
    axis.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    axis.set_ylim(-1.25, 1.25)
    axis.set_ylabel("Correlation with estimated rate per mile", color=MUTED)
    axis.set_title("quote_signal flips direction between months and carries no signal in Nov-Dec", loc="left", fontsize=12, fontweight="bold", color=INK)
    style_axes(axis)
    save(figure, "quote_signal_by_month.png")


# --------------------------------------------------------------------------
# 4. What moves the price level over time
# --------------------------------------------------------------------------
def audit_time_structure(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    section("4. WHAT MOVES THE PRICE LEVEL OVER TIME")
    clean = train[~flag_label_outliers(train)].dropna(subset=["weight", "market_index"]).copy()
    clean["log_distance"] = np.log(clean["distance"])
    clean["weight_abs"] = clean["weight"].abs()
    clean["equipment_day"] = clean["equipment"] + "|" + clean["date"].dt.strftime("%Y-%m-%d")
    clean["lane"] = clean["pickup"] + ">" + clean["delivery"]

    # log(rate) = equipment-by-day level + lane effect + smooth(distance) + smooth(weight) + b * market_index
    encoder = OneHotEncoder()
    design = sp.hstack([
        encoder.fit_transform(clean[["equipment_day", "lane"]]),
        sp.csr_matrix(SplineTransformer(n_knots=12).fit_transform(clean[["log_distance"]])),
        sp.csr_matrix(SplineTransformer(n_knots=8).fit_transform(clean[["weight_abs"]])),
        sp.csr_matrix(clean[["market_index"]].to_numpy()),
    ]).tocsr()
    model = Ridge(alpha=1e-4, solver="sparse_cg", tol=1e-10, max_iter=20000).fit(design, np.log(clean["posted_rate"]))
    residual = np.log(clean["posted_rate"]) - model.predict(design)
    print(f"A simple additive model (daily level per equipment + lane + distance + weight + market_index) leaves "
          f"{residual.std():.2%} unexplained noise per load.")
    print(f"market_index effect: +0.10 in the index -> {model.coef_[-1] * 0.10:+.1%} in rate")

    names = encoder.get_feature_names_out()
    is_day = np.array([name.startswith("equipment_day_") for name in names])
    level = pd.Series(model.coef_[: len(names)][is_day], index=[name[len("equipment_day_"):] for name in names[is_day]])
    level = level.rename_axis("key").reset_index(name="level")
    level[["equipment", "date"]] = level["key"].str.split("|", expand=True)
    level["date"] = pd.to_datetime(level["date"])
    daily = level.pivot(index="date", columns="equipment", values="level")[EQUIPMENT]
    daily = (daily - daily.loc[:"2025-01-31"].mean()) * 100  # % change vs each equipment's own January

    print("\nPrice level by equipment, % above its own January average (market_index effect already removed):")
    print("  month   " + "   ".join(f"{name:>16}" for name in EQUIPMENT) + "    (first day -> last day)")
    for month, group in daily.groupby(daily.index.month):
        cells = "   ".join(f"{group[name].iloc[0]:+6.1f} -> {group[name].iloc[-1]:+5.1f}" for name in EQUIPMENT)
        note = "  <- quarter-end month" if month % 3 == 0 else ""
        print(f"  {month:>5}   {cells}{note}")
    print("  -> steady upward drift, plus a ramp through each quarter-end month (Mar, Jun, Sep) that resets on the 1st.")
    print("     December is the next quarter-end month.")

    market = pd.concat([train, valid]).groupby("date")["market_index"].mean()
    weekly_cycle = (market - market.rolling(7, center=True).mean()).groupby(market.index.dayofweek).mean()
    smooth = market - market.index.dayofweek.map(weekly_cycle)
    jumps = smooth.diff()
    print("\nmarket_index = slow curve + fixed weekly cycle + rare sudden shifts")
    print("  weekly cycle Mon..Sun: " + " ".join(f"{value:+.2f}" for value in weekly_cycle))
    for date, size in jumps[jumps.abs() > 0.05].items():
        # two days before vs days +1..+3 (two, so the Oct shift is not mixed with the Sep 30 reset)
        one_day = pd.DateOffset(days=1)
        before = daily.loc[date - 2 * one_day : date - one_day].mean().mean()
        after = daily.loc[date + one_day : date + 3 * one_day].mean().mean()
        print(f"  sudden shift on {date:%Y-%m-%d}: index {size:+.2f}; price level moved a further {after - before:+.1f}% beyond the usual index effect")
    print(f"  no sudden shifts in the validation period (largest day-to-day move {jumps.loc['2025-11-02':].abs().max():.3f})")

    figure, axis = plt.subplots(figsize=(10.4, 4.6), dpi=160)
    for name, color in zip(EQUIPMENT, (BLUE, ORANGE, AQUA)):
        axis.plot(daily.index, daily[name], color=color, linewidth=2, label=name)
    axis.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    axis.annotate("ramp through each\nquarter-end month", xy=(pd.Timestamp("2025-06-24"), daily["Flatbed"].loc["2025-06-24"]),
                  xytext=(pd.Timestamp("2025-04-22"), 11.3), fontsize=9, color=MUTED,
                  arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    axis.set_xlim(daily.index[0], daily.index[-1] + pd.DateOffset(days=3))
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.set_ylabel("% above own January average", color=MUTED)
    axis.set_title("Daily price level by equipment, after removing lane, distance, weight and market index", loc="left", fontsize=12, fontweight="bold", color=INK)
    style_axes(axis)
    save(figure, "daily_price_level.png")

    figure, axis = plt.subplots(figsize=(10.4, 3.8), dpi=160)
    axis.axvspan(pd.Timestamp("2025-11-01"), market.index[-1], color="#f2f2f2", zorder=0)
    axis.text(pd.Timestamp("2025-12-01"), 1.43, "validation period", ha="center", fontsize=9, color=MUTED)
    axis.plot(market.index, market, color=BLUE, linewidth=1.2)
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.set_ylim(0.7, 1.5)
    axis.set_ylabel("Daily average market_index", color=MUTED)
    axis.set_title("market_index: slow curve, weekly cycle and three sudden shifts", loc="left", fontsize=12, fontweight="bold", color=INK)
    style_axes(axis)
    save(figure, "market_index_daily.png")


# --------------------------------------------------------------------------
# 5. Random split vs splitting by date
# --------------------------------------------------------------------------
def audit_split_choice(train: pd.DataFrame) -> None:
    section("5. A RANDOM SPLIT OVERSTATES ACCURACY")
    frame = add_basic_features(train)
    frame["clean"] = ~flag_label_outliers(train)

    def score(fit_rows: pd.DataFrame, test_rows: pd.DataFrame, features: list[str]) -> float:
        fit_rows, test_rows = fit_rows[fit_rows["clean"]], test_rows[test_rows["clean"]]
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)
        model.fit(fit_rows[features], np.log(fit_rows["posted_rate"]))
        return mape(test_rows["posted_rate"], np.exp(model.predict(test_rows[features])))

    random_fit, random_test = train_test_split(frame, test_size=0.2, random_state=0)
    splits = [("random 80/20", random_fit, random_test)]
    for label, cut, end in (("fit Jan-Jun, test Jul-Aug", "2025-07-01", "2025-09-01"),
                            ("fit Jan-Jul, test Aug", "2025-08-01", "2025-09-01"),
                            ("fit Jan-Aug, test Sep-Oct", "2025-09-01", "2025-11-01")):
        splits.append((label, frame[frame["date"] < cut], frame[(frame["date"] >= cut) & (frame["date"] < end)]))

    print("Same plain gradient-boosting model, error (MAPE) on correctly-labelled test loads:")
    print(f"  {'split':<28}{'without quote_signal':>22}{'with quote_signal':>20}")
    for label, fit_rows, test_rows in splits:
        without = score(fit_rows, test_rows, BASE_FEATURES)
        with_signal = score(fit_rows, test_rows, BASE_FEATURES + ["quote_signal"])
        print(f"  {label:<28}{without:>21.2f}%{with_signal:>19.2f}%")
    print("  -> August is the only training month where quote_signal is noise, as it is in Nov-Dec.")


# --------------------------------------------------------------------------
# Figure helpers
# --------------------------------------------------------------------------
def style_axes(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#b3b3b3")
    axis.tick_params(colors=MUTED, length=0, labelsize=9)


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(FIGURES / name, facecolor="white")
    plt.close(figure)
    print(f"\n[figure saved: eda/figures/{name}]")


def main() -> None:
    train, valid = load()
    audit_quality(train, valid)
    audit_shift(train, valid)
    audit_quote_signal(train, valid)
    audit_time_structure(train, valid)
    audit_split_choice(train)


if __name__ == "__main__":
    main()
