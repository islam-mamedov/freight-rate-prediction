# Step 1: data audit and modelling plan

> Written before the model was built. Where numbers differ, `docs/02_results.md` is
> current: six backtest splits were run instead of four, boosting was dropped, the
> drift is 0.59% a month, city effects range from -2.8% to +4.1%, and 14 validation
> loads are on lanes between known cities that training never saw.

Every number in the findings comes from `eda/audit.py` (printed output saved in
`eda/audit_output.txt`, figures in `eda/figures/`). The backtest numbers in
"Early evidence" came from throwaway experiments and will be rebuilt as proper
project code in step 2.

## 1. Findings

### Data quality
| Issue | Training | Validation | Planned handling |
|---|---|---|---|
| Negative weight (sign error; sizes match normal weights) | 292 | 145 | Take the absolute value |
| Missing weight | 300 (0.6%) | 165 (1.4%) | Fill with the median, add a "was missing" flag |
| Missing market_index | 374 (0.8%) | 249 (2.1%) | Fill with that day's average index |
| Corrupted posted_rate (below 0.5x or above 2x the typical rate, nothing in between) | 677 (1.4%) | unknown | Drop from training; score backtests with and without them |
| Weight capped at 5,000 / 47,500 lb, distance floored at 70 miles | 1,236 / 48 | 308 / 21 | Leave as is |

No duplicate IDs or rows, no gaps in dates, no inconsistent city names, and each
city has one fixed pair of coordinates in both files.

### quote_signal is a trap
- Jan-Mar, Jun, Sep: `quote_signal` is almost exactly the rate per mile.
- Apr, May, Jul, Oct: it is 4.15 minus the rate per mile, so the direction is reversed.
- Aug: it is unrelated noise.
- The switch always happens on the 1st of a month.
- Nov-Dec (validation): checked without labels, by comparing `quote_signal`
  with a rate-per-mile estimate built from lane, distance, equipment and
  weight. Correlation is -0.01 in both months, and its mean and spread
  (2.05 / 0.22) match August exactly. It is noise in the period we must predict.

A model trained with it looks excellent on a random split and then relies on a
column that means nothing in November and December.

### What sets the price
`log(rate)` is close to a sum of separate effects, with about 1.3% random noise
per load that no model can remove:

1. **Distance** (dominant, smooth curve) and **weight** (smaller, curved).
2. **Equipment**: Dry Van lowest, Flatbed about 7% higher, Reefer about 12% higher.
3. **City/region**: each city shifts the rate by up to +/-3%, the same for
   pickup and delivery, and neighbouring cities are similar (Texas and the Gulf
   high, Northeast and Great Lakes low).
4. **Lane**: each directed lane has its own extra offset of about 1%, stable
   over time and not predictable from anything else.
5. **market_index**: +0.10 in the index is about +1.2% in rate. The index is a
   daily series: slow curve, fixed weekly cycle, and three sudden shifts
   (Apr 16, Jul 25, Oct 3). At each shift the price moved about 1% more than
   the index alone explains.
6. **Time**: a steady drift of about +0.5% a month, plus a ramp through each
   quarter-end month (Mar, Jun, Sep) that resets on the 1st of the next month.
   The ramp reaches about +3% for Dry Van, +5% for Reefer and +8% for Flatbed.
   No holiday or day-of-week effect remains once the index is included.

### How validation differs from training
- It is later in time (Nov-Dec), so the drift has to be extended, and
  **December is a quarter-end month**.
- Eight cities are new (Allentown, Charlotte, Chicago, Jackson, Knoxville,
  Laredo, Norfolk, San Diego): 1,447 rows (12%). Every other validation lane
  already appears in training, usually 10+ times.
- market_index stays inside the training range and shows no sudden shift.

## 2. Decisions

1. **Do not use quote_signal for predictions.** Use it only as evidence in the report.
2. **Validate by date, never randomly.** Four rolling splits, each predicting
   the next two months, as the real task does:
   Jan-Apr -> May-Jun, Jan-Jun -> Jul-Aug, Jan-Jul -> Aug-Sep, Jan-Aug -> Sep-Oct.
   Two of them end in a quarter-end month, like the real task.
3. **Add a second check for new cities**: hold out 8 cities at a time and
   score only the loads that touch them.
4. **Model the structure directly, then let boosting clean up.**
   - Stage 1, a regularised linear model on log(rate): distance and weight
     curves, equipment, city effects, shrunken lane effects, market_index,
     linear time trend, and a quarter-end ramp per equipment.
   - Stage 2, gradient boosting (LightGBM, CatBoost) on what stage 1 leaves.
   - A plain boosted model is kept as the baseline. Trees cannot extend a
     trend or apply a ramp to a month they have never seen, which is why they
     lose on date-based splits.
5. **New cities**: estimate their city effect from the nearest known cities.
6. **Train on clean labels and predict the typical rate.** If Spotter's hidden
   labels also contain corrupted values, nothing can predict those rows.
7. **Report several metrics** (MAE, RMSE, MAPE, median error, bias), because
   the scoring metric is not stated.

## 3. Early evidence (to be rebuilt in step 2)

Error (MAPE) on correctly-labelled loads, four date-based splits:

| Model | Jan-Apr -> May-Jun | Jan-Jun -> Jul-Aug | Jan-Jul -> Aug-Sep | Jan-Aug -> Sep-Oct | Average |
|---|---|---|---|---|---|
| Boosting with quote_signal and month | 2.71% | 3.37% | 2.50% | 2.22% | 2.70% |
| Boosting, no quote_signal, month features | 2.60% | 4.50% | 2.16% | 2.37% | 2.91% |
| Boosting, no quote_signal, trend and ramp features | 2.60% | 2.23% | 1.61% | 1.91% | 2.09% |
| Structural model (stage 1 only) | 1.29% | 1.75% | 1.30% | 1.34% | 1.42% |

- The floor set by random noise is about 1.1%.
- Jan-Jun -> Jul-Aug is the weak split: the July 25 market shift happens inside
  the test period and the model reads 1.3% high.
- New cities: 2.0% error if their city effect is ignored, 1.4% using nearby
  cities, against 1.2% for known lanes.

## 4. December chart (Lexington to Fort Wayne, Dry Van)

`december_chart_inputs.csv` has no market_index. Plan: use each day's average
index from `validation.csv`, since the index is a market-wide daily number.
Expected shape: a weekly wave of about +/-1%, rising about 3% across the month.

## 5. Assumptions that cannot be checked on Nov-Dec

- The drift continues at the same pace.
- December ramps like March, June and September did.
- The price level reached after the October 3 shift holds, with no new shift
  (the index shows none in Nov-Dec).

These are the main risk. Step 2 should test how much each one moves the
backtest results, and step 3 should challenge them.

## 6. Step 2 build list

1. Virtual environment with pinned versions (the scorer needs pandas below 3;
   this machine's default Python has pandas 3).
2. `src/`: cleaning, features, structural model, boosting stage, backtest runner.
3. Run the backtests, choose the final model, check the three assumptions above.
4. Train on Jan-Oct, write `validation_predictions.csv`, fill the December file, run `score.py`.
5. Git repository, with data and virtual environment handled deliberately.
