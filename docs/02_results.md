# Step 2: model results

Reproduce with `python -m src.backtest` and `python -m src.stress`.
Tables are saved in `results/`.

## Backtests

Error (MAPE, %) on correctly labelled loads. Each split trains on everything before
the test period and predicts the next two months.

| Model | Apr-May | May-Jun | Jun-Jul | Jul-Aug | Aug-Sep | Sep-Oct | Average |
|---|---|---|---|---|---|---|---|
| Median rate per mile | 5.12 | 6.04 | 5.19 | 3.62 | 3.47 | 3.48 | 4.49 |
| LightGBM with quote_signal | 7.61 | 3.99 | 3.72 | 3.73 | 2.92 | 2.35 | 4.05 |
| LightGBM | 2.76 | 2.20 | 1.92 | 2.04 | 1.62 | 1.64 | 2.03 |
| CatBoost | 2.66 | 2.05 | 2.74 | 1.60 | 1.58 | 1.56 | 2.03 |
| Structural, no market shifts | 1.31 | 1.28 | 1.30 | 1.73 | 1.29 | 1.32 | 1.37 |
| **Structural (final)** | **1.31** | **1.23** | **1.22** | **1.20** | **1.18** | **1.19** | **1.22** |
| Structural + LightGBM | 1.29 | 1.23 | 1.23 | 1.20 | 1.18 | 1.19 | 1.22 |
| Structural + CatBoost | 1.30 | 1.23 | 1.22 | 1.20 | 1.18 | 1.19 | 1.22 |

- Final model, other metrics (average of the six splits): MAE $29, RMSE $42,
  median error 1.04%, bias -0.1%.
- With the corrupted test labels left in: MAPE 3.6%, MAE $82, RMSE $614. Those
  1.4% of rows cannot be predicted by any model and dominate RMSE.
- Each load carries about 1.42% random noise (the audit's 1.3% was measured on the
  same rows the model was fitted to, so it was slightly low), so about 1.18% is the best possible
  score on Sep-Oct. The model scores 1.19%.

- Features were chosen on these same six splits, so 1.22% is slightly optimistic, by
  at most about 0.04 points given the noise floor. There is no untouched hold-out.
- LightGBM and CatBoost were not tuned, so the gap to them is somewhat overstated.
  The fairer test is boosting on top of the structural model, which adds nothing.
- The model uses `validation.csv` features (each day's average market index and the new
  cities' coordinates). It never uses labels from the test period.

## What changed since the plan

1. **Market shifts became a feature.** The market index jumped on Apr 16, Jul 25 and
   Oct 3, and prices moved more than the index alone explains. The size of each jump
   can be read from the index, which is also available for Nov-Dec, so it is a fair
   feature. It fixed the weakest split (Jul-Aug: 1.73% to 1.20%), using an effect
   learned from the April jump only.
2. **Long hauls react more to the market.** Boosting on top of the structural model
   first gave a small gain on every split. Tracing it led to one effect, market index
   times distance. Adding that single term gave the same gain.
3. **Boosting was dropped.** With that term in place it no longer helps on every
   split, which was the rule set in the plan. After the first split the differences
   are about 0.001 in either direction.

## New cities

Eight cities at a time were hidden completely, then loads touching one of them priced:

| City effect | Error (MAPE) |
|---|---|
| No city effects at all | 2.42% |
| Hidden city priced at the average city | 2.05% |
| Hidden city priced from neighbours (used) | 1.42% |

Laredo is the exception among the eight new cities. It is about 230 miles from its nearest
known city and at the southern edge of the map, so its effect is extended outward
rather than averaged between neighbours. That adds up to about 1% of doubt on 195 loads.

## Assumptions about November and December

**Quarter-end ramp.** Average mispricing in the last ten days of a quarter the model
had not seen:

| Test | Model | Dry Van | Reefer | Flatbed |
|---|---|---|---|---|
| June, learned from March | with ramp | +0.1% | -0.1% | +0.1% |
| June | without ramp | -1.5% | -3.6% | -5.5% |
| September, learned from March and June | with ramp | +0.1% | +0.2% | -0.1% |
| September | without ramp | -2.2% | -4.0% | -6.3% |

**Trend.** The fitted slope stayed between 0.55% and 0.63% a month whichever month
training stopped.

**Market shifts.** The fitted effect stayed between 0.77% and 0.81% per 0.10 of index
jump. The index shows no jump in Nov-Dec.

How far the average prediction would move if one of these were wrong:

| If instead | November | December | Dec 21-31 |
|---|---|---|---|
| December has no quarter-end ramp | 0.0% | -2.0% | -3.4% |
| Trend stops on October 31 | -0.3% | -0.9% | -1.1% |
| Market shifts are left out | -0.6% | -0.7% | -0.7% |

Score to expect on correct labels, simulated with the measured noise per load:

| If the truth is | Overall | November | December |
|---|---|---|---|
| The model's assumptions hold | 1.2% | 1.2% | 1.2% |
| Trend stops on October 31 | 1.3% | 1.2% | 1.4% |
| December has no quarter-end ramp | 1.8% | 1.2% | 2.4% |
| No ramp and the trend stops | 2.2% | 1.2% | 3.1% |

The December ramp is the largest remaining risk. It appeared in all three quarter-ends
in the data, but a fourth-quarter end has never been observed. The same goes for a
holiday effect: the data shows none on earlier holidays, but it has no Thanksgiving or
Christmas.

## December chart

Lexington to Fort Wayne, Dry Van, 32,000 lb: $842 on Dec 1 to $886 on Dec 31. The
weekly wave comes from the market index and the climb from the ramp and trend. The
chart file has no market_index, so each day uses that date's average from
`validation.csv`.
