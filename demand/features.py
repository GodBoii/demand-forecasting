"""Features for the global LightGBM model.

Every sales-based feature is lagged by at least HORIZON days, so one model forecasts the whole
91-day window directly: no recursive feeding of forecasts back in, and nothing from inside the
forecast window can leak into its own features.
"""
import numpy as np
import pandas as pd

HORIZON = 91
LAGS = [91, 98, 105, 112, 119, 126, 182, 364, 371, 728]
WINDOWS = [7, 28, 91, 182, 364]
CALENDAR = ["dayofweek", "month", "dayofyear", "weekofyear", "dayofmonth", "year"]


def calendar(dates: pd.Series) -> pd.DataFrame:
    d = pd.DatetimeIndex(dates)
    return pd.DataFrame({"dayofweek": d.day_of_week, "month": d.month, "dayofyear": d.day_of_year,
                         "weekofyear": d.isocalendar().week.to_numpy().astype(int), "dayofmonth": d.day,
                         "year": d.year}, index=dates.index)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: one row per store-item-date, sorted by store, item, date. Returns df with feature columns."""
    out = df.copy()
    out[CALENDAR] = calendar(out.date)
    g = out.groupby(["store", "item"], sort=False).sales
    base = g.shift(HORIZON)
    for lag in LAGS:
        out[f"lag_{lag}"] = g.shift(lag)
    gb = base.groupby([out.store, out.item], sort=False)
    for w in WINDOWS:
        out[f"mean_{w}"] = gb.transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
    # Same weekday over the 13 most recent weeks we are allowed to see (lags 91, 98, ..., 175).
    out["same_weekday_13w"] = np.mean([g.shift(HORIZON + 7 * k) for k in range(13)], axis=0)
    # Growth: the latest allowed quarter against the same quarter a year earlier.
    out["yoy_growth"] = out.mean_91 / g.shift(HORIZON + 364).groupby([out.store, out.item], sort=False) \
        .transform(lambda s: s.rolling(91, min_periods=45).mean())
    out["store"] = out.store.astype("category")
    out["item"] = out.item.astype("category")
    return out


FEATURES = (["store", "item", *CALENDAR] + [f"lag_{l}" for l in LAGS] + [f"mean_{w}" for w in WINDOWS]
            + ["same_weekday_13w", "yoy_growth"])
