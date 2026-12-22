"""The interactive page must give the same prices as the Python model.

Runs the page's own pricing code with Node, so it is skipped if Node is not installed.
"""
import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.data import DATA, EQUIPMENT, ROOT, load_validation

PAGE = ROOT / "docs" / "index.html"


def page_prices(loads: list[dict]) -> np.ndarray:
    html = PAGE.read_text(encoding="utf-8")
    data = re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S).group(1)
    pricing = re.search(r'<script id="pricing">(.*?)</script>', html, re.S).group(1)
    program = f"const model = {data}.model;{pricing}\nconst loads = {json.dumps(loads)};\nconsole.log(JSON.stringify(loads.map(load => priceOf(model, load))));"
    return np.array(json.loads(subprocess.run(["node"], input=program, capture_output=True, text=True, check=True).stdout))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_page_matches_the_submitted_predictions():
    html = PAGE.read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S).group(1))
    position = {city["name"]: i for i, city in enumerate(data["model"]["cities"])}

    validation = load_validation()
    rows = validation[validation["weight"].notna() & validation["market_index"].notna()]
    loads = [
        {"pickup": position[row.pickup], "delivery": position[row.delivery], "equipment": EQUIPMENT.index(row.equipment),
         "miles": row.distance, "weight": abs(row.weight), "day": row.date.dayofyear - 1, "index": row.market_index}
        for row in rows.itertuples()
    ]
    submitted = pd.read_csv(ROOT / "validation_predictions.csv").set_index("load_id")["predicted_rate"]
    assert np.abs(page_prices(loads) - submitted[rows["load_id"]].to_numpy()).max() < 0.02

    chart = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    lane = {"pickup": position["Lexington"], "delivery": position["Fort Wayne"], "equipment": 0, "miles": 360, "weight": 32_000}
    december = page_prices([lane | {"day": day.dayofyear - 1} for day in chart["date"]])
    assert np.abs(december - chart["predicted_rate"]).max() < 0.02
