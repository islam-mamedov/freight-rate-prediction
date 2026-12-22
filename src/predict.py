"""Train the final model on January-October and write both prediction files.

    python -m src.predict

Creates validation_predictions.csv and fills predicted_rate in data/december_chart_inputs.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DATA, ROOT, city_coordinates, corrupted_labels, daily_market, load_train, load_validation, prepare
from .structural import StructuralModel


def train_final() -> tuple[StructuralModel, pd.DataFrame]:
    raw_train, raw_validation = load_train(), load_validation()
    market = daily_market(raw_train, raw_validation)
    train = prepare(raw_train, market)
    train = train[~corrupted_labels(train)]
    return StructuralModel(city_coordinates(raw_train, raw_validation)).fit(train), market


def predict_validation(model: StructuralModel, market: pd.DataFrame) -> pd.DataFrame:
    validation = prepare(load_validation(), market)
    rates = pd.Series(np.exp(model.predict(validation)), index=validation["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(rates).round(2)
    return template[["load_id", "predicted_rate"]]


def predict_december(model: StructuralModel, market: pd.DataFrame) -> pd.DataFrame:
    """The chart file has no market_index, so each day uses the market-wide average for that date."""
    chart = pd.read_csv(DATA / "december_chart_inputs.csv")
    inputs = chart.assign(date=pd.to_datetime(chart["date"]), market_index=np.nan)
    chart["predicted_rate"] = np.exp(model.predict(prepare(inputs, market))).round(2)
    return chart


def main() -> None:
    model, market = train_final()
    predictions, december = predict_validation(model, market), predict_december(model, market)
    predictions.to_csv(ROOT / "validation_predictions.csv", index=False)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"validation_predictions.csv: {len(predictions):,} loads, average ${predictions['predicted_rate'].mean():,.2f}")
    low, high = december["predicted_rate"].min(), december["predicted_rate"].max()
    print(f"data/december_chart_inputs.csv: {len(december)} days, ${low:,.2f} to ${high:,.2f}")


if __name__ == "__main__":
    main()
