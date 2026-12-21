# Store-Item Demand Forecasting: From Forecast Error to Safety Stock

[**First contribution**](CONTRIBUTING.md) · [Open tasks](https://github.com/gaurang2-6/demand-forecasting/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)

**One global LightGBM model forecasts 91 days of daily demand for 500 store-item pairs with 10.8%
WAPE on an untouched Q4 2017 holdout. That beats Prophet fitted per series (11.6%), last year's
same day (15.3%) and the hand-made "average of the last four weeks" (19.8%), and LightGBM is the
most accurate in every one of the four backtest quarters. Turned into stock, it meets a 95%
weekly service target with 16% less safety stock than Prophet and 34% less than the seasonal
naive forecast, which misses the target (91% of weeks served).**

| | |
|---|---|
| Data | 913,000 daily sales rows: 10 stores × 50 items, 2013–2017 |
| Validation | Rolling-origin backtest: four back-to-back 91-day windows in 2017, training window expands; Q4 is the holdout |
| Models | Seasonal naive, 4-week weekday average, Prophet (one per series), LightGBM (one global model) |
| Business output | Safety stock per store-item for 90/95/98% service, checked against real Q4 demand |

---

## Problem

A retailer reorders every week for 500 store-item combinations. Order too little and the shelf is
empty; order too much and cash sits in the stockroom. The safety stock that protects against
stock-outs has to cover **forecast error**, so a better forecast is worth exactly the stock it
lets you stop holding. This project measures that in units and days of demand rather than
stopping at an accuracy score.

## Data

| Dataset | Rows | Source |
|---|---:|---|
| Store Item Demand Forecasting Challenge | 913,000 (date, store, item, sales) | [Kaggle](https://www.kaggle.com/competitions/demand-forecasting-kernels-only), via a [public mirror](https://github.com/ugursaricam/store-item-demand-forecasting) |

`demand/data.py` downloads the file on first run, checks its SHA-256, and validates it before
anything else runs: required columns, no nulls, no negative sales, no duplicate rows, and no gaps
(every series must have all 1,826 days).

The data has strong, regular patterns, which is why the simple baselines are hard to beat by much:

![Demand history](reports/figures/history.png)

![Seasonality](reports/figures/seasonality.png)

## Approach

```mermaid
flowchart LR
    A[train.csv] --> B[Validate:<br>complete daily grid]
    B --> C[Features lagged ≥ 91 days:<br>lags · rolling means · calendar · YoY growth]
    B --> D[Baselines:<br>seasonal naive · weekday average]
    B --> E[Prophet<br>per series]
    C --> F[LightGBM<br>one global model]
    D & E & F --> G[Rolling-origin backtest<br>Q1 · Q2 · Q3 · Q4 holdout]
    G --> H[Accuracy:<br>WAPE · sMAPE · bias · RMSE]
    G --> I[Weekly errors Q1–Q3 →<br>safety stock per store-item]
    I --> J[Replay Q4:<br>service level · leftovers · lost units]
```

**Direct, not recursive.** Every sales feature is lagged by at least 91 days (the forecast
horizon), so one model forecasts the whole quarter in one pass and nothing from inside the
forecast window can reach its own features. A test scrambles every sale after the cutoff and
checks the features don't change.

**Features** (`demand/features.py`): lags of 91–126, 182, 364, 371 and 728 days; rolling means over
7 to 364 days ending 91 days back; the same weekday over the latest 13 visible weeks; year-over-year
growth; calendar fields; store and item as categories. Trained on `log1p(sales)`.

**Baselines** are what a planner might do without a model: the same day 52 weeks earlier, and the
average of the same weekday over the last four weeks.

**Time-based CV.** Four 91-day windows starting on Mondays (2 Jan, 3 Apr, 3 Jul, 2 Oct 2017) so
weeks line up with order cycles. Q1–Q3 are used to compare models and to calibrate safety stock;
Q4 is only scored at the end.

## Results

![Backtest](reports/figures/backtest.png)

| Model | CV WAPE (Q1–Q3) | Holdout WAPE (Q4) | Holdout bias | Holdout RMSE | Seconds per fold |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | 14.5% | 15.3% | −4.2% | 10.9 | 0.1 |
| 4-week weekday average | 17.2% | 19.8% | +13.3% | 14.4 | 0.1 |
| Prophet (per series) | 10.9% | 11.6% | −0.4% | 8.2 | 87 |
| **LightGBM (global)** | **10.4%** | **10.8%** | **−0.2%** | **7.7** | 34 |

- LightGBM has the lowest WAPE in all four quarters, and on the holdout it beats Prophet on 91% of
  the 500 individual series.
- It is also 2.5× faster than fitting 500 Prophet models, and it's one model to maintain instead
  of 500.
- The weekday average swings from −19% bias in Q2 (it can't see the spring ramp coming) to +13% in
  Q4 (it carries the summer level into autumn). That's the failure mode of a rule with no notion
  of seasonality.

![Example forecast](reports/figures/forecast_example.png)

![Feature importance](reports/figures/feature_importance.png)

The model leans on the same weekday a year earlier (lags 364 and 371 carry 90% of the split
gain), then adjusts the level with the yearly mean (4%) and the two-year lag (2%).

## What this means for stock planning

For each model, the safety stock per store-item is `z × RMS of its weekly forecast errors in
Q1–Q3`. Each week of Q4 then orders up to *forecast + safety stock*, and we count what actually
happens against real demand.

![Safety stock](reports/figures/safety_stock.png)

| 95% service target | Safety stock (units) | Days of demand | Weeks fully served | Fill rate | Lost units in Q4 |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **17,370** | **0.64** | **95.1%** | 99.9% | 2,896 |
| Prophet | 20,674 | 0.76 | 95.6% | 99.9% | 2,863 |
| Seasonal naive | 26,246 | 0.96 | 90.6% ✗ | 99.7% | 8,393 |
| 4-week weekday average | 57,854 | 2.12 | 100.0% | 100.0% | 0 |

- **LightGBM hits the target with the least buffer:** 3,300 fewer units than Prophet (−16%) and
  8,900 fewer than seasonal naive (−34%) across the 500 store-items, at the same service.
- **Seasonal naive under-delivers.** Its errors grew from Q1–Q3 to Q4, so stock sized on past
  errors served only 91% of weeks and lost almost 3× as many units.
- **The weekday average "works" by brute force.** Its huge Q2 miss inflated its safety stock to
  over two days of demand. That means no stock-outs, but 83k units left over on an average week,
  about 5× LightGBM's leftovers.
- The same ordering holds at 90% and 98% targets (`reports/results.md`).

**Recommendation:** use the global LightGBM forecast with per-store-item safety stock from
rolling weekly errors, and re-estimate the errors each quarter. Keep the seasonal-naive forecast
as a fallback and a monitor: if LightGBM's rolling WAPE gets close to it, something in the data
or the pipeline has changed.

**Limits.** This dataset is synthetic-looking and very regular (no promotions, no stock-outs in
the sales history, no new items), which is why every model's error is low. Real demand needs
censored-demand handling and promotion features. Lead time is taken as one week; longer lead
times scale safety stock by roughly √(lead time).

## How to run

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                                # downloads the data on first run
python -m demand.backtest --quick                  # 10 series, about a minute
python -m demand.backtest                          # all 500 series, about 10 minutes
```

The full run writes `reports/results.md` and every chart in `reports/figures/`. GitHub Actions
runs the tests and the quick backtest on every push.

```
demand/
  data.py       download, checksum, validation
  features.py   lag / rolling / calendar features (all lagged ≥ horizon)
  models.py     seasonal naive, weekday average, Prophet, LightGBM
  evaluate.py   WAPE / sMAPE / bias / RMSE, weekly errors, safety stock, stock replay
  backtest.py   rolling-origin backtest + stock planning
  report.py     results.md and charts
tests/          leakage, fold layout, baselines and metrics checked by hand
```

## Contributing

To work on forecast accuracy without downloading the dataset, install the dependencies
above and run `python -m pytest -q tests/test_demand.py -k metrics`. Include a small
example with expected values when proposing a metric change.

- Pass non-empty sales and forecast arrays of the same shape. A column vector and
  a flat vector would otherwise produce pairwise errors instead of aligned errors.
- When total sales are zero, WAPE and relative bias return NaN. RMSE and sMAPE
  still measure the forecast error. A pair of zeros contributes zero to sMAPE.
- For new features, check that changing sales after the forecast cutoff cannot
  affect predictions at that cutoff. Run the full tests and quick backtest before
  submitting a model change. Include the affected folds and baseline comparison.

## Demo

The charts above are the output of a single `python -m demand.backtest`. The full numbers,
including every fold and all three service levels, are in
[`reports/results.md`](reports/results.md).

## License

MIT
