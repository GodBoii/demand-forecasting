"""Forecast accuracy metrics and the stock-planning translation of forecast error."""
import numpy as np
import pandas as pd
from scipy.stats import norm

KEYS = ["store", "item"]


def metrics(y, f) -> dict:
    """For zero total sales, WAPE and relative bias are undefined (NaN)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    if y.shape != f.shape or y.size == 0:
        raise ValueError("sales and forecasts must have matching, non-empty shapes")
    total = y.sum()
    denom = np.abs(y) + np.abs(f)
    smape = np.where(denom == 0, 0, 2 * np.abs(f - y) / np.where(denom == 0, 1, denom))
    return {"wape": np.abs(f - y).sum() / total if total else np.nan, "smape": smape.mean() * 100,
            "bias": (f - y).sum() / total if total else np.nan, "rmse": float(np.sqrt(np.mean((f - y) ** 2)))}


def weekly(pred: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Daily rows (date, store, item, sales, forecast) -> 7-day order cycles counted from `start`."""
    week = (pred.date - start).dt.days // 7
    return pred.assign(week=week).groupby([*KEYS, "week"], as_index=False)[["sales", "forecast"]].sum()


def safety_stock(calibration: pd.DataFrame, service: float = 0.95) -> pd.Series:
    """Per store-item: z x root-mean-square weekly error (bias counts as error too)."""
    err = calibration.sales - calibration.forecast
    rmse = (err ** 2).groupby([calibration.store, calibration.item]).mean() ** 0.5
    return (norm.ppf(service) * rmse).rename("safety_stock")


def stock_outcome(holdout: pd.DataFrame, ss: pd.Series) -> dict:
    """Order up to forecast + safety stock each week; see what happens against real demand."""
    h = holdout.join(ss, on=KEYS)
    stock = h.forecast + h.safety_stock
    short = (h.sales - stock).clip(lower=0)
    left = (stock - h.sales).clip(lower=0)
    weeks_per_series = h.groupby(KEYS).size().iloc[0]
    return {"safety_stock_units": ss.sum(),
            "safety_stock_days": ss.sum() / (h.sales.sum() / (weeks_per_series * 7)),
            "cycle_service_level": float((short == 0).mean()), "fill_rate": 1 - short.sum() / h.sales.sum(),
            "avg_leftover_units": left.sum() / weeks_per_series, "lost_units": short.sum()}
