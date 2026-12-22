# Freight rate prediction

Predicts the posted rate of 12,000 truckloads in November and December 2025 from
48,000 priced loads in January to October.

The final model has 1.22% average error (MAPE) across six backtests that each predict
the next two months. Untuned LightGBM and CatBoost get 2.0% on the same cleaned data.
Random noise in the rates puts the best achievable score at about 1.18%.

For November and December I expect about 1.2% if December prices climb the way March,
June and September did, and about 1.8% if they do not. Both figures are for correct
labels. 1.4% of the training rates are corrupted, and with rows like those left in the
backtest error is 3.6%.

The full write-up is in [report/report.pdf](report/report.pdf). There is also an
[interactive page](https://islam-mamedov.github.io/freight-rate-prediction/) where you
can pick a load and see how the model builds its price.

## Run it

Needs Python 3.12 or newer (built and tested on 3.13). Older versions cannot install the
pinned packages. Put Spotter's `train_test.csv`, `validation.csv` and
`validation_predictions_template.csv` in `data/` (they are not republished here).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.predict      # trains the model, writes both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The backtest and the tests also need LightGBM, which on macOS requires
`brew install libomp`. The tests read the data files, so copy those in first. One test runs
the interactive page's code with Node and is skipped if Node is not installed.

Optional:

```bash
python -m src.backtest     # compares every model on six date-based splits
python -m src.stress       # tests the assumptions behind the Nov-Dec forecast
python -m pytest -q        # checks cleaning, model and output files
python eda/audit.py        # reproduces the data findings and figures
python report/build_report.py   # rebuilds the PDF report from results/
python -m explainer.build  # rebuilds the interactive page, docs/index.html
```

## How it works

Cleaning is in `src/data.py`. It fixes negative weights, fills gaps, removes the 1.4% of
training rates that are corrupted and drops `quote_signal`, which reverses direction
between months and is noise in November and December.

The model is in `src/structural.py`. It is one regression on log(rate) that adds up
distance, weight, equipment, city, lane, market index, trend and a quarter-end ramp.
New cities take the level of their neighbours, and lanes with few loads are shrunk
towards zero.

Validation is in `src/backtest.py`. Every test trains on the past and predicts the next
two months. I never use a random split.

## Files

The deliverables are `validation_predictions.csv`, `data/december_chart_inputs.csv`
(with `predicted_rate` filled in) and `scorer_results/candidate_december.png`, the chart
from `score.py`. The code is in `src/`, the data audit in `eda/`, the saved backtest
tables in `results/` and the report in `report/`. `docs/data_findings.md` and
`docs/model_results.md` have the details behind the report. `explainer/` builds the
interactive page, `docs/index.html`.
