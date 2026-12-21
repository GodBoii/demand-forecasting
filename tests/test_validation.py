"""Small data checks for contributors. No network or forecasting models needed."""
import pandas as pd
import pytest

from demand.data import validate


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
