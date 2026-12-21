# Contributing to Demand Forecasting

Start with the [open tasks](https://github.com/gaurang2-6/demand-forecasting/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22). Check the comments and linked pull requests for work already in progress. If the issue is free, leave a short note about the case you plan to test.

## Run a small test first

Fork the repository, clone your fork, then open a terminal in the repository root. CI uses Python 3.11.

```sh
git switch -c fix/calendar-validation
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```sh
python -m pip install -r requirements-validation.txt
python -m pytest -q tests/test_validation.py
```

These tests use four rows of synthetic sales data. They run offline after installation. The example covers one store missing a day. What if both stores miss the same date?

## Propose a fix

1. Add a small failing test that demonstrates the bug. For data checks, reuse `example_sales()` in `tests/test_validation.py` or build a smaller example.
2. Change the relevant function. Run the same test again and check a valid input too.
3. For forecasting changes, install `requirements.txt`, then run `python -m pytest -q` and `python -m demand.backtest --quick`. The full suite downloads the dataset on first use. The quick backtest uses ten series.
4. Commit the relevant files and push your branch to your fork. Open a pull request against `gaurang2-6/demand-forecasting:main`. Link the issue, explain the result and include the commands you ran.

Keep downloaded datasets, local environments and unrelated generated reports out of the diff. For changes to model accuracy, compare against the same folds and explain how you checked for leakage.
