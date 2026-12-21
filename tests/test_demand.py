import numpy as np
import pandas as pd
import pytest

from demand import data, evaluate, models
from demand.backtest import FOLD_STARTS
from demand.features import FEATURES, HORIZON, make_features


@pytest.fixture(scope="module")
def df():
    return data.load()


@pytest.fixture(scope="module")
def small(df):
    return df[df.store.eq(1) & df.item.le(2)].reset_index(drop=True)


def test_data_is_a_complete_grid(df):
    assert len(df) == 10 * 50 * 1826 and df.date.max() == pd.Timestamp("2017-12-31")


@pytest.mark.parametrize("breakage, message", [
    (lambda d: d.iloc[1:], "gaps"),
    (lambda d: pd.concat([d, d.head(1)]), "duplicate"),
    (lambda d: d.assign(sales=d.sales.where(d.index != 0, -1)), "negative"),
])
def test_validation_rejects_bad_data(small, breakage, message):
    with pytest.raises(ValueError, match=message):
        data.validate(breakage(small))


def test_features_do_not_see_inside_the_forecast_window(small):
    """Scramble every sale after the cutoff: features for the next 91 days must not change."""
    cutoff = FOLD_STARTS[-1] - pd.Timedelta(days=1)
    window = small.date.between(cutoff + pd.Timedelta(days=1), cutoff + pd.Timedelta(days=HORIZON))
    scrambled = small.assign(sales=small.sales.where(small.date <= cutoff, 10_000))
    a, b = make_features(small)[window], make_features(scrambled)[window]
    pd.testing.assert_frame_equal(a[FEATURES], b[FEATURES])


def test_folds_are_back_to_back_mondays_ending_on_the_last_day():
    assert all(d.day_of_week == 0 for d in FOLD_STARTS)
    assert (np.diff(FOLD_STARTS).astype("timedelta64[D]").astype(int) == HORIZON).all()
    assert FOLD_STARTS[-1] + pd.Timedelta(days=HORIZON - 1) == pd.Timestamp("2017-12-31")


def test_seasonal_naive_is_the_same_day_52_weeks_earlier(small):
    dates = pd.date_range("2017-10-02", periods=7)
    f = models.seasonal_naive(small[small.date < dates[0]], dates)
    past = small.set_index(["date", "store", "item"]).sales
    for row in f.itertuples():
        assert row.forecast == past[(row.date - pd.Timedelta(days=364), row.store, row.item)]


def test_weekday_average_by_hand():
    hist = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=28), "store": 1, "item": 1,
                         "sales": np.arange(28)})
    f = models.weekday_average(hist, pd.date_range("2024-01-29", periods=7))
    # Mondays in history are days 0, 7, 14, 21 -> mean 10.5; each later weekday adds 1.
    assert f.forecast.tolist() == [10.5 + k for k in range(7)]


def test_metrics_by_hand():
    m = evaluate.metrics([10, 20, 0], [12, 15, 0])
    assert np.isclose(m["wape"], 7 / 30) and np.isclose(m["bias"], -3 / 30)
    assert np.isclose(m["smape"], (2 * 2 / 22 + 2 * 5 / 35 + 0) / 3 * 100)


def test_safety_stock_covers_the_target_share_of_weeks():
    rng = np.random.default_rng(0)
    n = 5000
    calib = pd.DataFrame({"store": 1, "item": 1, "forecast": 100.0, "sales": 100 + rng.normal(0, 10, n)})
    hold = pd.DataFrame({"store": 1, "item": 1, "week": range(n), "forecast": 100.0,
                         "sales": 100 + rng.normal(0, 10, n)})
    out = evaluate.stock_outcome(hold, evaluate.safety_stock(calib, 0.95))
    assert abs(out["cycle_service_level"] - 0.95) < 0.015


@pytest.mark.parametrize("forecast, smape, rmse", [
    ([0, 0], 0, 0),
    ([3, 4], 200, np.sqrt(12.5)),
])
def test_metrics_without_sales(forecast, smape, rmse):
    with np.errstate(divide="raise", invalid="raise"):
        result = evaluate.metrics([0, 0], forecast)
    assert np.isnan(result["wape"])
    assert np.isnan(result["bias"])
    assert result["smape"] == pytest.approx(smape)
    assert result["rmse"] == pytest.approx(rmse)


@pytest.mark.parametrize("sales, forecast", [
    ([], []),
    ([1, 2], [1]),
    ([[1], [2]], [1, 2]),
])
def test_metrics_reject_invalid_shapes(sales, forecast):
    with pytest.raises(ValueError, match="matching, non-empty"):
        evaluate.metrics(sales, forecast)
