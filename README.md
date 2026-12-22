# Freight rate prediction

Predicts the posted rate of 12,000 truckloads in November and December 2025 from
48,000 priced loads in January to October.

**Result:** 1.22% average error (MAPE) across six backtests that each predict the
next two months, against 2.0% for LightGBM or CatBoost on the same cleaned data.
Random noise in the rates puts the best achievable score at about 1.18%.

## Run it

Python 3.13. Put Spotter's `train_test.csv`, `validation.csv` and
`validation_predictions_template.csv` in `data/` (they are not republished here).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.predict      # trains the model, writes both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

On macOS, LightGBM also needs `brew install libomp`. It is used only by the backtest.

Optional:

```bash
python -m src.backtest     # compares every model on six date-based splits
python -m src.stress       # tests the assumptions behind the Nov-Dec forecast
python -m pytest -q        # checks cleaning, model and output files
python eda/audit.py        # reproduces the data findings and figures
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
| `docs/` | Audit and plan, results, Spotter's original readme |
| `tests/` | Automated checks |
