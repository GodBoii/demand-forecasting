"""Small data checks for contributors. No network or forecasting models needed."""
import numpy as np
import pandas as pd
import pytest

from demand import data
from demand.data import load, validate


def example_sales():
    return pd.DataFrame({
        "date": pd.to_datetime(["2017-01-01", "2017-01-02"] * 2),
        "store": [1, 1, 2, 2],
        "item": [7, 7, 7, 7],
        "sales": [0, 4, 5, 2],
    })


def test_complete_grid_accepts_unsorted_rows():
    rows = example_sales().iloc[[2, 1, 3, 0]]
    pd.testing.assert_frame_equal(validate(rows), rows)


def test_one_store_missing_a_day():
    with pytest.raises(ValueError, match="gaps"):
        validate(example_sales().iloc[1:])


def test_duplicate_for_one_store():
    rows = example_sales()
    with pytest.raises(ValueError, match="duplicate"):
        validate(pd.concat([rows, rows.iloc[:1]], ignore_index=True))


def test_missing_sales_column():
    with pytest.raises(ValueError, match="sales"):
        validate(example_sales().drop(columns="sales"))


@pytest.mark.parametrize("bad_sale, match", [
    (2.75, "fractional"),
    (-0.25, "negative"),
    (np.inf, "non-finite"),
    (-np.inf, "non-finite"),
    (np.iinfo(np.int32).max + 1, "int32"),
])
def test_validate_rejects_invalid_sales_values(bad_sale, match):
    rows = example_sales().astype({"sales": "float64"})
    rows.loc[0, "sales"] = bad_sale
    with pytest.raises(ValueError, match=match):
        validate(rows)


def test_validate_accepts_whole_float_sales():
    rows = example_sales()
    rows["sales"] = [0.0, 2.0, 5.0, 2.0]
    pd.testing.assert_frame_equal(validate(rows), rows)


@pytest.mark.parametrize("bad_sale, match", [
    (2.75, "fractional"),
    (-0.25, "negative"),
    ("inf", "non-finite"),
    (np.iinfo(np.int32).max + 1, "int32"),
])
def test_load_rejects_invalid_sales_before_casting(tmp_path, monkeypatch, bad_sale, match):
    csv_path = tmp_path / "train.csv"
    rows = example_sales()
    rows["sales"] = [bad_sale, 4, 5, 2]
    rows.to_csv(csv_path, index=False)
    monkeypatch.setattr(data, "download", lambda _path=None: csv_path)
    with pytest.raises(ValueError, match=match):
        load(csv_path)


def test_load_preserves_int32_for_valid_whole_sales(tmp_path, monkeypatch):
    csv_path = tmp_path / "train.csv"
    rows = example_sales()
    rows["sales"] = [0, 2.0, 5, 2]
    rows.to_csv(csv_path, index=False)
    monkeypatch.setattr(data, "download", lambda _path=None: csv_path)
    loaded = load(csv_path)
    assert loaded["store"].dtype == np.int32
    assert loaded["item"].dtype == np.int32
    assert loaded["sales"].dtype == np.int32
    assert loaded["sales"].tolist() == [0, 2, 5, 2]
