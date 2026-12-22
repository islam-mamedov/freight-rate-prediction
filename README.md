# Freight rate prediction

Predicts the posted rate of 12,000 truckloads in November and December 2025 from
48,000 priced loads in January to October.

**Result:** 1.22% average error (MAPE) across six backtests that each predict the
next two months, against 2.0% for untuned LightGBM or CatBoost on the same cleaned
data. Random noise in the rates puts the best achievable score at about 1.18%.

**What to expect on November and December:** about 1.2% if December prices climb the
way March, June and September did, and about 1.8% if they do not. Both figures are for
correct labels. 1.4% of the training rates are corrupted; with rows like those left in,
the backtest error is 3.6%.

The full write-up is in [report/report.pdf](report/report.pdf). To see how the model builds a
price, open the [interactive page](https://islam-mamedov.github.io/freight-rate-prediction/):
pick a load and every effect is shown.

## Run it

Needs Python 3.12 or newer (built and tested on 3.13); older versions cannot install the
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

1. **Clean** (`src/data.py`): fix negative weights, fill gaps, remove the 1.4% of
   training rates that are corrupted, and drop `quote_signal`, which reverses
   direction between months and is noise in November and December.
2. **Model** (`src/structural.py`): one regression on log(rate) that adds up
   distance, weight, equipment, city, lane, market index, trend and a quarter-end
   ramp. New cities borrow from their neighbours; rarely seen lanes are shrunk.
3. **Validate** (`src/backtest.py`): always train on the past and test on the next
   two months, never a random split.

## Files

| Path | Contents |
|---|---|
| `validation_predictions.csv` | Final predictions |
| `data/december_chart_inputs.csv` | December chart inputs with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | Chart from `score.py` |
| `src/` | Cleaning, model, backtest, stress tests, prediction |
| `results/` | Backtest and stress-test tables |
| `eda/` | Data audit, its output and figures |
| `report/` | PDF report and the script that builds it |
| `docs/` | Data findings, model results and the interactive explainer |
| `explainer/` | Template and script that build `docs/index.html` |
| `tests/` | Automated checks |
