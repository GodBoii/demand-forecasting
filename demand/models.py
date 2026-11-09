"""The four forecasters. Each takes history up to a cutoff and returns a forecast for the next days.

All of them return a frame with columns date, store, item, forecast.
"""
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from demand.features import FEATURES

KEYS = ["store", "item"]
LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_estimators=800,
                  verbose=-1, random_state=42)


def future_frame(history: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    series = history[KEYS].drop_duplicates()
    return series.merge(pd.DataFrame({"date": dates}), how="cross")[["date", *KEYS]]


def seasonal_naive(history: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Same day 52 weeks earlier: keeps the weekday and the time of year."""
    out = future_frame(history, dates)
    past = history[["date", *KEYS, "sales"]].assign(date=lambda d: d.date + pd.Timedelta(days=364))
    out = out.merge(past, on=["date", *KEYS], how="left").rename(columns={"sales": "forecast"})
    return out.astype({"forecast": float})


def weekday_average(history: pd.DataFrame, dates: pd.DatetimeIndex, weeks: int = 4) -> pd.DataFrame:
    """What many stores do by hand: average of the same weekday over the last few weeks."""
    cutoff = history.date.max()
    recent = history[history.date > cutoff - pd.Timedelta(weeks=weeks)]
    avg = recent.assign(dow=recent.date.dt.day_of_week).groupby([*KEYS, "dow"]).sales.mean() \
        .rename("forecast").reset_index()
    out = future_frame(history, dates).assign(dow=lambda d: d.date.dt.day_of_week)
    return out.merge(avg, on=[*KEYS, "dow"], how="left").drop(columns="dow")


def _prophet_one(key, s: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    from prophet import Prophet
    logging.getLogger("cmdstanpy").disabled = True
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                seasonality_mode="multiplicative")
    m.fit(s.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]])
    f = m.predict(pd.DataFrame({"ds": dates}))
    return pd.DataFrame({"date": dates, "store": key[0], "item": key[1], "forecast": f.yhat.clip(lower=0).to_numpy()})


def prophet(history: pd.DataFrame, dates: pd.DatetimeIndex, n_jobs: int = -1) -> pd.DataFrame:
    """One Prophet model per store-item, with weekly and yearly multiplicative seasonality."""
    parts = Parallel(n_jobs=n_jobs)(delayed(_prophet_one)(k, s, dates) for k, s in history.groupby(KEYS))
    return pd.concat(parts, ignore_index=True)


def fit_lightgbm(train: pd.DataFrame) -> lgb.LGBMRegressor:
    """One global model for all 500 series, trained on log(1 + sales)."""
    train = train[train.lag_364.notna()]
    return lgb.LGBMRegressor(**LGB_PARAMS).fit(train[FEATURES], np.log1p(train.sales))


def lightgbm(featured: pd.DataFrame, cutoff: pd.Timestamp, dates: pd.DatetimeIndex):
    """featured: the full featured frame. Features are lagged >= the horizon, so test rows are safe."""
    model = fit_lightgbm(featured[featured.date <= cutoff])
    test = featured[featured.date.isin(dates)]
    out = test[["date", *KEYS]].assign(forecast=np.expm1(model.predict(test[FEATURES])).clip(0))
    return out.astype({"store": int, "item": int}), model
