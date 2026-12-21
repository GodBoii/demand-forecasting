"""Write reports/results.md and the charts in reports/figures/ from a backtest run."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GREY = "#a3a29e"
LABELS = {"seasonal_naive": "Seasonal naive", "weekday_average": "4-week weekday average",
          "prophet": "Prophet (per series)", "lightgbm": "LightGBM (global)"}
STYLE = {"seasonal_naive": (GREY, "-"), "weekday_average": (INK2, "--"), "prophet": (ORANGE, "-"),
         "lightgbm": (BLUE, "-")}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / "figures" / f"{name}.png", dpi=150)
    plt.close(fig)


def fig_history(r, out):
    daily = r["df"].groupby("date").sales.sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(daily.index, daily / 1000, color=GRID, lw=0.8, label="Daily units")
    ax.plot(daily.index, daily.rolling(28, center=True).mean() / 1000, color=BLUE, label="28-day average")
    ax.set(ylabel="Units sold per day, all stores (thousands)")
    ax.legend(loc="upper left")
    ax.set_title("Demand grows every year and peaks each July", pad=12)
    save(fig, out, "history")


def fig_seasonality(r, out):
    df = r["df"]
    dow = df.groupby(df.date.dt.day_of_week).sales.mean()
    month = df.groupby(df.date.dt.month).sales.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [7, 12]})
    for ax, s, labels, title in [(axes[0], dow / dow.mean(), list("MTWTFSS"), "Day of week"),
                                 (axes[1], month / month.mean(), list("JFMAMJJASOND"), "Month")]:
        ax.bar(range(len(s)), s.values - 1, bottom=1, color=BLUE, width=0.65)
        ax.axhline(1, color=INK2, lw=1)
        ax.set_xticks(range(len(s)), labels)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylim(0.6, 1.35)
    axes[0].set_ylabel("Demand vs. average (1.0 = average)")
    fig.suptitle("Sundays sell 1.5x a Monday; July sells 1.9x January", x=0.01, ha="left",
                 fontweight="bold", fontsize=13, color=INK)
    save(fig, out, "seasonality")


def fig_backtest(r, out):
    fm = r["fold_metrics"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name in LABELS:
        g = fm[fm.model == name].sort_values("fold_start")
        color, ls = STYLE[name]
        x = range(len(g))
        ax.plot(x, g.wape * 100, color=color, ls=ls, marker="o", ms=7, mec=SURFACE, mew=1.5, label=LABELS[name])
        ax.annotate(LABELS[name], (len(g) - 1, g.wape.iloc[-1] * 100), xytext=(10, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    starts = sorted(fm.fold_start.unique())
    ax.set_xticks(range(len(starts)), [f"Q{i + 1} 2017" + ("\n(holdout)" if i == len(starts) - 1 else "")
                                       for i in range(len(starts))])
    ax.set(ylabel="WAPE, % of units (lower is better)", ylim=(0, None), xlim=(-0.2, len(starts) + 0.9))
    ax.legend(loc="lower left", ncol=2)
    ax.set_title("LightGBM is the most accurate in every quarter", pad=12)
    save(fig, out, "backtest")


def fig_example(r, out, store=2, item=28):
    p = r["pred"]
    holdout = p[p.fold_start == p.fold_start.max()]
    p = holdout[(holdout.store == store) & (holdout.item == item)]
    if p.empty and r.get("quick"):
        # The CI subset does not include the full report's example series.
        store, item = holdout[["store", "item"]].sort_values(["store", "item"]).iloc[0]
        p = holdout[(holdout.store == store) & (holdout.item == item)]
    if p.empty:
        raise ValueError(f"No holdout predictions for store {store}, item {item}")
    fig, ax = plt.subplots(figsize=(9, 4))
    actual = p[p.model == "lightgbm"].sort_values("date")
    ax.plot(actual.date, actual.sales, color=INK, lw=1, label="Actual")
    for name in ["prophet", "lightgbm"]:
        g = p[p.model == name].sort_values("date")
        ax.plot(g.date, g.forecast, color=STYLE[name][0], lw=1.8, label=LABELS[name])
    ax.set(ylabel="Units per day")
    ax.legend(loc="upper right", ncol=3)
    ax.set_ylim(0, actual.sales.max() * 1.25)
    ax.set_title(f"Holdout forecast for store {store}, item {item} (Oct–Dec 2017)", pad=12)
    save(fig, out, "forecast_example")


def fig_stock(r, out):
    s = r["stock"][r["stock"].target_service == 0.95].set_index("model").loc[list(LABELS)].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    colors = [BLUE if m == "lightgbm" else GREY for m in s.index]
    ax.barh([LABELS[m] for m in s.index], s.safety_stock_days, color=colors, height=0.6)
    for i, (m, row) in enumerate(s.iterrows()):
        ax.annotate(f"{row.safety_stock_days:.2f} days  ·  {row.cycle_service_level:.0%} of weeks fully served",
                    (row.safety_stock_days, i), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Safety stock for a 95% service target (days of average demand)",
           xlim=(0, s.safety_stock_days.max() * 1.9))
    ax.set_title("LightGBM meets the 95% target with the least safety stock", pad=12)
    save(fig, out, "safety_stock")


def fig_importance(r, out):
    imp = r["importance"].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(imp.index, imp.values * 100, color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Share of total split gain (%)")
    ax.set_title("Last year's same weekday holds 90% of the gain", pad=12)
    save(fig, out, "feature_importance")


def table(df, fmt=None, index=False):
    fmt = fmt or {}
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt.get(c, str)(v) for c, v in zip(cols, row)) + " |")
    return "\n".join(lines)


def write(r):
    out = ROOT / "reports" / ("quick" if r["quick"] else "")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    f4, pct, f2 = (lambda v: f"{v:.4f}"), (lambda v: f"{v:.1%}"), (lambda v: f"{v:,.2f}")
    s = r["summary"].round(4)
    wins = r["wins"]
    stock = r["stock"].assign(model=lambda d: d.model.map(LABELS)).sort_values(["target_service", "safety_stock_units"])
    lines = ["# Results (generated by `python -m demand.backtest`)", "",
             f"- Series: {r['df'].groupby(['store', 'item']).ngroups} store-item pairs, "
             f"{r['df'].date.min().date()} to {r['df'].date.max().date()}, {len(r['df']):,} rows",
             "- Backtest: four 91-day windows in 2017, expanding training window; Q4 is the holdout", "",
             "## Accuracy (CV = mean of Q1–Q3; holdout = Q4)", "",
             table(s, {c: f4 for c in s.columns}, index=True), "",
             "## By fold", "", table(r["fold_metrics"], {c: f4 for c in ["wape", "smape", "bias", "rmse"]}), "",
             f"On the holdout, LightGBM has lower WAPE than Prophet on {wins['lightgbm_beats_prophet']:.0%} of "
             f"the series and beats every other method on {wins['lightgbm_beats_every_other']:.0%}.", "",
             "## Stock planning on the holdout (weekly order cycles, safety stock from Q1–Q3 errors)", "",
             table(stock, {"target_service": pct, "safety_stock_units": lambda v: f"{v:,.0f}",
                           "safety_stock_days": f2, "cycle_service_level": pct, "fill_rate": pct,
                           "avg_leftover_units": lambda v: f"{v:,.0f}", "lost_units": lambda v: f"{v:,.0f}"}), "",
             "## LightGBM feature importance (gain share, holdout model)", "",
             table(r["importance"].head(15).rename("gain_share").to_frame(), {"gain_share": pct}, index=True), ""]
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    for fig in (fig_history, fig_seasonality, fig_backtest, fig_example, fig_stock, fig_importance):
        try:
            fig(r, out)
        except (KeyError, IndexError) as e:   # quick runs lack some series
            print(f"skipped {fig.__name__}: {e!r}")
    print(f"Wrote {out / 'results.md'} and figures")
