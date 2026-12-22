# Data findings

Reproduce with `python eda/audit.py`. The printed output is saved in
`eda/audit_output.txt` and the figures in `eda/figures/`.

## Data quality

| Issue | Training | Validation | Handling |
|---|---|---|---|
| Corrupted posted_rate (below 0.5x or above 2x similar loads) | 677 (1.4%) | unknown | Removed from training; backtests scored with and without them |
| Negative weight | 292 | 145 | Absolute value: the sizes match normal weights, so these are sign errors |
| Missing weight | 300 (0.6%) | 165 (1.4%) | Filled with 31,500 lb (the median), plus a "was missing" flag |
| Missing market_index | 374 (0.8%) | 249 (2.1%) | Filled with that day's average |
| Weight at the 5,000 or 47,500 lb limit | 1,236 | 308 | Left as is |
| Distance at the 70-mile floor | 48 | 21 | Left as is |

There are no duplicate IDs or rows, no missing dates and no inconsistent city names.
Each city has one pair of coordinates, the same in both files. Many are not the real
location (Los Angeles is almost 400 miles too far south), but they agree with the
`distance` column, which is about 1.18 times the straight line between them. The model only
uses them to decide which cities are close together, so I kept them as given.

## quote_signal

- January to March, June and September: almost exactly the rate per mile.
- April, May, July and October: 4.15 minus the rate per mile, so the direction is reversed.
- August: unrelated to the rate.
- November and December have no labels, so I compared `quote_signal` with a rate per mile
  estimated from lane, distance, equipment and weight. The correlation is -0.01 in both
  months, and the mean and spread (2.05 and 0.22) match August.

The direction changes on the 1st of the month. A model that uses this column scores
well on a random split, then depends on noise in the months it has to predict. It is
left out of the model.

## What sets the price

The logarithm of the rate is close to a sum of separate effects:

1. **Distance** is by far the largest, followed by equipment. Flatbed costs about 7%
   more than Dry Van and Reefer about 12% more.
2. **Weight** has a smaller, curved effect.
3. **City.** Each city shifts the rate by -2.8% to +4.1%, equally for pickup and
   delivery. Nearby cities are similar: Texas and the Gulf are high, the Northeast and
   the Great Lakes are low.
4. **Lane.** Each lane has its own offset of about 1%, stable over time.
5. **market_index.** An increase of 0.10 adds about 1.2%. The index has a slow curve, a
   weekly cycle and three sudden jumps (April 16, July 25 and October 3). At each jump
   prices moved about 1% more than the index alone explains.
6. **Time.** Prices rise about 0.6% a month. They also climb through March, June and
   September and drop back on the 1st of the next month. By month end the climb is about
   3% for Dry Van, 5% for Reefer and 8% for Flatbed.

I found no separate holiday or day-of-week effect once the index is included.

## How validation differs from training

- It covers later months, and December is a quarter-end month.
- Eight cities are new: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo,
  Norfolk and San Diego. They touch 1,447 loads (12%).
- Another 14 loads are on lanes between known cities that never appear in training.
- market_index stays inside the training range, with no sudden jumps.
