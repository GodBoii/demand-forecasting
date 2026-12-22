"""Rolling-origin backtest of four forecasters, then the stock-planning comparison.

    python -m demand.backtest            # all 500 series (~10 min, Prophet is the slow part)
    python -m demand.backtest --quick    # 10 series, for CI
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from demand import data, evaluate, models
from demand.features import HORIZON, make_features

# Four 91-day windows covering 2017, each starting on a Monday so weeks line up with order cycles.
# The first three choose and calibrate; the last one is the holdout nobody looks at until the end.
FOLD_STARTS = pd.to_datetime(["2017-01-02", "2017-04-03", "2017-07-03", "2017-10-02"])
MODELS = ["seasonal_naive", "weekday_average", "prophet", "lightgbm"]
SERVICE_LEVELS = [0.90, 0.95, 0.98]


def align_forecast(actual: pd.DataFrame, prediction: pd.DataFrame, model: str) -> pd.DataFrame:
    """Return one finite forecast per observed key, in observation order."""
    keys = ["date", *data.KEYS]
    missing_columns = {*keys, "forecast"} - set(prediction.columns)
    if missing_columns:
        raise ValueError(f"{model}: missing forecast columns: {sorted(missing_columns)}")
    try:
        rows = actual.merge(prediction[[*keys, "forecast"]], on=keys, how="left",
                            validate="one_to_one", indicator=True)
    except pd.errors.MergeError as exc:
        raise ValueError(f"{model}: duplicate forecast or observation keys: {exc}") from exc
    matched = rows["_merge"].eq("both").sum()
    if matched != len(actual) or matched != len(prediction):
        missing, extra = len(actual) - matched, len(prediction) - matched
        raise ValueError(f"{model}: {missing} missing and {extra} extra forecast keys")
    values = rows["forecast"]
    if not pd.api.types.is_any_real_numeric_dtype(values) or not np.isfinite(values).fillna(False).all():
        raise ValueError(f"{model}: forecasts must be finite real numbers")
    return rows.drop(columns="_merge").assign(model=model)


def run_fold(df, featured, start, quick):
    cutoff, dates = start - pd.Timedelta(days=1), pd.date_range(start, periods=HORIZON)
    history = df[df.date <= cutoff]
    actual = df[df.date.isin(dates)][["date", "store", "item", "sales"]]
    preds, timings, lgb_model = {}, {}, None
    for name in MODELS:
        t = time.time()
        if name == "lightgbm":
            preds[name], lgb_model = models.lightgbm(featured, cutoff, dates)
        else:
            preds[name] = getattr(models, name)(history, dates)
        timings[name] = time.time() - t
    out = pd.concat([align_forecast(actual, p, name) for name, p in preds.items()])
    return out.assign(fold_start=start), timings, lgb_model


def stock_planning(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    holdout_start = FOLD_STARTS[-1]
    for name, p in pred.groupby("model"):
        calib = pd.concat([evaluate.weekly(f, s) for s, f in p[p.fold_start < holdout_start].groupby("fold_start")])
        hold = evaluate.weekly(p[p.fold_start == holdout_start], holdout_start)
        for level in SERVICE_LEVELS:
            ss = evaluate.safety_stock(calib, level)
            rows.append({"model": name, "target_service": level, **evaluate.stock_outcome(hold, ss)})
    return pd.DataFrame(rows)


def series_wins(pred: pd.DataFrame) -> dict:
    hold = pred[pred.fold_start == FOLD_STARTS[-1]]
    w = hold.assign(err=(hold.forecast - hold.sales).abs()).groupby(["model", "store", "item"]) \
        .apply(lambda g: g.err.sum() / g.sales.sum(), include_groups=False).unstack("model")
    best_baseline = w.drop(columns="lightgbm").min(axis=1)
    return {"lightgbm_beats_prophet": float((w.lightgbm < w.prophet).mean()),
            "lightgbm_beats_every_other": float((w.lightgbm < best_baseline).mean()),
            "series_wape": w}


def main(quick: bool = False) -> dict:
    df = data.load()
    if quick:
        df = df[df.store.le(2) & df.item.le(5)].reset_index(drop=True)
    featured = make_features(df)
    preds, timings = [], []
    for start in FOLD_STARTS:
        p, t, lgb_model = run_fold(df, featured, start, quick)
        preds.append(p)
        timings.append(t)
        m = p.groupby("model").apply(lambda g: evaluate.metrics(g.sales, g.forecast)["wape"], include_groups=False)
        print(f"fold {start.date()}  " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    pred = pd.concat(preds, ignore_index=True)

    fold_metrics = pd.DataFrame([{"model": mname, "fold_start": s.date(), "holdout": s == FOLD_STARTS[-1],
                                  **evaluate.metrics(g.sales, g.forecast)}
                                 for (mname, s), g in pred.groupby(["model", "fold_start"])])
    cv = fold_metrics[~fold_metrics.holdout].groupby("model")[["wape", "smape", "bias", "rmse"]].mean()
    hold = fold_metrics[fold_metrics.holdout].set_index("model")[["wape", "smape", "bias", "rmse"]]
    summary = cv.add_prefix("cv_").join(hold.add_prefix("holdout_")).loc[MODELS]
    summary["seconds_per_fold"] = pd.DataFrame(timings).mean()
    importance = pd.Series(lgb_model.booster_.feature_importance("gain"), index=lgb_model.feature_name_) \
        .sort_values(ascending=False)

    r = {"df": df, "pred": pred, "fold_metrics": fold_metrics, "summary": summary,
         "stock": stock_planning(pred), "wins": series_wins(pred), "importance": importance / importance.sum(),
         "quick": quick}
    print(summary.round(4).to_string())
    print(r["stock"][r["stock"].target_service == 0.95].round(3).to_string())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    from demand import report
    report.write(main(args.quick))
