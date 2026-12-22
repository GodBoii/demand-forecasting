import numpy as np
import pandas as pd
import pytest

from demand import backtest


@pytest.fixture
def frames():
    actual = pd.DataFrame({
        "date": pd.to_datetime(["2017-01-03", "2017-01-02", "2017-01-02"]),
        "store": [1, 2, 1], "item": [1, 1, 2], "sales": [10, 30, 20],
    })
    forecast = actual.drop(columns="sales").assign(forecast=[11., 33., 22.])
    return actual, forecast


def test_shuffled_forecasts_keep_observation_order(frames):
    actual, forecast = frames
    result = backtest.align_forecast(actual, forecast.iloc[::-1], "test_model")
    expected = actual.assign(forecast=[11., 33., 22.], model="test_model")
    pd.testing.assert_frame_equal(result.reset_index(drop=True), expected)


@pytest.mark.parametrize("change, error", [
    (lambda p: p.iloc[1:], "missing"),
    (lambda p: pd.concat([p, p.iloc[:1].assign(item=9)]), "extra"),
    (lambda p: p.assign(item=[9, 1, 2]), "missing.*extra"),
    (lambda p: pd.concat([p, p.iloc[:1]]), "duplicate"),
], ids=["missing", "extra", "missing-and-extra", "duplicate"])
def test_forecast_keys_must_match(frames, change, error):
    actual, forecast = frames
    with pytest.raises(ValueError, match=f"test_model:.*{error}"):
        backtest.align_forecast(actual, change(forecast), "test_model")


def test_duplicate_observations_are_rejected(frames):
    actual, forecast = frames
    with pytest.raises(ValueError, match="test_model:.*duplicate"):
        backtest.align_forecast(pd.concat([actual, actual.iloc[:1]]), forecast, "test_model")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_fold_rejects_nonfinite_forecast(frames, monkeypatch, value):
    actual, forecast = frames
    forecast.loc[0, "forecast"] = value
    monkeypatch.setattr(backtest, "MODELS", ["seasonal_naive"])
    monkeypatch.setattr(backtest.models, "seasonal_naive", lambda history, dates: forecast)
    with pytest.raises(ValueError, match="seasonal_naive:.*finite"):
        backtest.run_fold(actual, None, backtest.FOLD_STARTS[0], quick=True)


@pytest.mark.parametrize("values", [
    pd.array([11., pd.NA, 22.], dtype="Float64"),
    ["11", "33", "22"],
    [11j, 33j, 22j],
    [True, False, True],
], ids=["nullable", "text", "complex", "boolean"])
def test_forecasts_must_be_real_numbers(frames, values):
    actual, forecast = frames
    with pytest.raises(ValueError, match="test_model:.*finite"):
        backtest.align_forecast(actual, forecast.assign(forecast=values), "test_model")


def test_missing_forecast_column_names_the_model(frames):
    actual, forecast = frames
    with pytest.raises(ValueError, match="test_model: missing forecast columns:.*forecast"):
        backtest.align_forecast(actual, forecast.drop(columns="forecast"), "test_model")
