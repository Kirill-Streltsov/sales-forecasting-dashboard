# Forecasting notes

How the Prophet model is set up and how well it does. The code is in
`forecasting/forecast.py`; this is the reasoning behind it.

## The series

Superstore records one row per product in an order, so the first step is to sum
`Sales` to one number per calendar day (`forecasting/data.py`). Days with no
orders are filled with zero rather than left as gaps, so Prophet sees a regular
daily frequency. That gives 1,458 days from 2015-01-03 to 2018-12-30, of which
about 220 are genuine no-order days.

## The model

Prophet with three components modelled separately:

- **Weekly seasonality** - the day-of-week pattern, which is strong here and
  not the usual weekday/weekend split: Thursday and Friday are the weak days
  (no orders at all on about 40% of them, averages of $690 and $1,160) while
  Saturday and Tuesday are the strongest (about $2,050). The dates in this
  sample extract appear to be shifted, so the pattern says little about real
  shopping habits, but modelling it soaks it up instead of leaving it in the
  noise.
- **Yearly seasonality** - the within-year shape, including the Q4 ramp.
- **US public holidays** - added with `add_country_holidays`, so spikes and
  dips around holidays get their own component rather than distorting the
  weekly and yearly curves.

The confidence interval is set to 90% (`interval_width=0.9`). Predictions and
their lower bound are floored at zero, because a negative daily sales figure is
not meaningful.

The dashboard needs a forecast for every region and category the user can pick,
so `scripts/train_forecast.py` fits the model once per slice (5 regions
including "All" × 4 categories including "All" = 20 models) and stacks the
results into `outputs/forecast.csv`.

## How well it does

`forecasting/forecast.backtest` holds out the last 90 days of the overall
series, fits on the rest, and scores the forecast against the held-out days:

- **90-day total within about 13% of actual.** This is what a sales forecast is
  actually used for, and it is the honest headline. The model slightly
  under-forecasts because the last quarter of 2018 kept growing.
- **Day-level WAPE around 70%.** Daily sales are spiky - a single large order
  moves a day a lot - so the day-to-day error is naturally high. WAPE
  (`sum|error| / sum|actual|`) is used instead of MAPE because many days have
  zero sales, which would make a plain MAPE blow up.

Two more checks put these in context:

- **A seasonal-naive baseline.** Predicting each held-out day with the same
  weekday 52 weeks earlier misses the 90-day total by about 22%, against
  Prophet's 13%, so the model clearly earns its keep on the number that
  matters. Day by day the two are level (WAPE 70% each): no model predicts
  which day a large order lands on.
- **Interval coverage.** The 90% interval contains 81% of the held-out days,
  so it is somewhat too narrow. That is expected from Prophet, whose interval
  covers trend changes and noise but not the uncertainty in the seasonal
  shape, and it is worth reading the band as optimistic.

The interval is drawn by simulation, so `forecasting/forecast.py` seeds it;
retraining on the same machine reproduces `outputs/forecast.csv` exactly. On a
different platform Stan's optimizer can land slightly differently (the backtest
total error came out at -12.4% instead of -12.6% on an Intel Mac), which does
not change any of the rounded figures above.

All of these are written to `outputs/forecast_metrics.json`, and the aggregate
ones are shown under the forecast chart in the app, so the day-level noise is
not the only thing on display.

## What I would do next

- Model at weekly granularity for a smoother headline series, and keep the
  daily model only for the day-of-week story.
- Add promotion and discount regressors - `Discount` is in the data and clearly
  moves sales.
- Cross-validate the horizon with `prophet.diagnostics` rather than a single
  hold-out.
- Try multiplicative seasonality (sales grew 29% in 2017 and 20% in 2018, so
  the seasonal swings probably grow with them) and widen the interval until its coverage
  matches the nominal 90%.
- Reconcile the slice forecasts so the regions add up to the "All" forecast;
  today each slice is fitted on its own.
