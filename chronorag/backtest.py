"""The full test: forecast every day of 2026 as if it were tomorrow, and score it in Snowflake.

    python -m chronorag.backtest            use the saved foundation model forecasts (one minute, no GPU, no PyTorch)
    python -m chronorag.backtest --fresh    run Toto 2.0 and Chronos-2 again (about 20 minutes on a CPU)

All choices (models, k, blend settings) were made on July to December 2025. 2026 was only used for this report.
"""

import argparse
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from . import battery, blend, chart, models, retrieve, vectors, warehouse
from .days import Days, from_table

ROOT = Path(__file__).parent.parent
CSV, SAVED, OUTPUT = ROOT / "data" / "germany.csv.gz", ROOT / "data" / "foundation.npz", ROOT / "results"
WARM_UP_FROM, TEST_FROM = "2025-10-01", "2026-01-01"
# Both foundation models were already public by then, so they can't have seen these prices in training
UNSEEN_FROM = "2026-06-01"


def foundation_forecasts(days: Days, start: int, end: int, fresh: bool) -> dict[str, np.ndarray]:
    if not fresh:
        saved = np.load(SAVED)
        first = days.index(str(saved["first_day"]))
        return {k: saved[k][start - first : end - first].astype(float) for k in saved.files if k != "first_day"}
    day_off = np.repeat((days.kind > 0).astype(float)[:, None], 24, axis=1)
    known = {"residual": days.residual, "load": days.load, "solar": days.solar, "wind": days.wind, "day_off": day_off}
    runs = {
        "Toto 2.0, prices only": lambda: models.toto(days, start, end),
        "Chronos-2, prices only": lambda: models.chronos(days, start, end),
        "Chronos-2 + weather and demand": lambda: models.chronos(days, start, end, known),
    }
    output = {}
    for name, run in runs.items():
        began = time.time()
        output[name] = run()
        print(f"{name}: {time.time() - began:.0f} s", flush=True)
    return output


def forecast_all(days: Days, index, start: int, end: int, fresh: bool) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """All forecasts, each of shape (days, 24, 3) with ranges or (days, 24) without."""
    actual = days.price[start:end]
    vector = retrieve.make_vectors(days, start)
    retrieve.fill_index(index, days, vector)
    all_forecasts = {
        "Same hour last week": models.last_week(days, start, end),
        "Regression, last 364 days": models.regression(days, start, end),
        "Similar-day model, but on recent days": retrieve.similar_day_regression(
            index, days, vector, start, end, recent_only=True),
        "Similar-day model (Pinecone)": retrieve.similar_day_regression(index, days, vector, start, end),
        **foundation_forecasts(days, start, end, fresh),
    }
    members = [all_forecasts["Chronos-2 + weather and demand"][..., 1], all_forecasts["Similar-day model (Pinecone)"]]
    mixed, weights = blend.blend(members, actual)
    all_forecasts["ChronoRAG (both blended)"] = blend.ranges(mixed, actual)
    return all_forecasts, weights


def save(conn, run_id: str, days: Days, start: int, forecasts: dict[str, np.ndarray]) -> None:
    tables = []
    for name, f in forecasts.items():
        n = len(f)
        has_range = f.ndim == 3
        tables.append(pd.DataFrame({
            "run_id": run_id, "model": name,
            "day": np.repeat(days.dates[start : start + n].date, 24), "hour": np.tile(np.arange(24), n),
            "low": f[..., 0].ravel() if has_range else np.nan,
            "price": (f[..., 1] if has_range else f).ravel(),
            "high": f[..., 2].ravel() if has_range else np.nan,
        }))
    warehouse.append(conn, "ml", "forecasts", pd.concat(tables))


def leaderboard(conn, run_id: str) -> pd.DataFrame:
    return warehouse.query(conn, """
        select model, avg(error) as mae, avg(iff(day >= %s, error, null)) as mae_unseen,
               avg(pinball) as pinball, avg(inside) as inside, count(*) as hours
        from ml.errors where run_id = %s and day >= %s group by model order by mae desc
    """, (UNSEEN_FROM, run_id, TEST_FROM))


def difference(better: np.ndarray, worse: np.ndarray, actual: np.ndarray) -> tuple[float, float, float]:
    """How much smaller the error is, in percent, with a 95% interval from resampling whole weeks."""
    a, b = (np.abs(f - actual).mean(1) for f in (better, worse))
    weeks = np.arange(len(a)) // 7
    rng = np.random.default_rng(0)
    totals = np.array([[a[weeks == w].sum(), b[weeks == w].sum()] for w in range(weeks[-1] + 1)])
    draws = totals[rng.integers(0, len(totals), (5000, len(totals)))].sum(1)
    low, high = np.quantile(100 * (1 - draws[:, 0] / draws[:, 1]), [0.025, 0.975])
    return 100 * (1 - a.sum() / b.sum()), low, high


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--fresh", action="store_true")
    args.add_argument("--max-error", type=float, help="fail if ChronoRAG's error is larger than this")
    a = args.parse_args()
    OUTPUT.mkdir(exist_ok=True)

    print(f"Warehouse: {'Snowflake' if warehouse.is_real() else 'local Snowflake emulator (fakesnow)'}")
    print(f"Vectors:   {'Pinecone' if vectors.is_real() else 'local stand-in for Pinecone'}\n")
    conn = warehouse.connect()
    warehouse.load_raw(conn, CSV)
    days = from_table(warehouse.query(conn, "select * from mart.hours"))
    start, test, end = days.index(WARM_UP_FROM), days.index(TEST_FROM), len(days.dates)
    index = vectors.open_index(retrieve.make_vectors(days, start).shape[1])
    forecasts, weights = forecast_all(days, index, start, end, a.fresh)
    if a.fresh:
        np.savez_compressed(OUTPUT / "foundation.npz", first_day=WARM_UP_FROM,
                            **{k: v.astype(np.float32) for k, v in forecasts.items() if "Toto" in k or "Chronos-" in k})

    run_id = uuid.uuid4().hex
    save(conn, run_id, days, start, forecasts)
    scores = leaderboard(conn, run_id).set_index("model")
    actual = days.price[test:end]

    def middle(name):
        f = forecasts[name][test - start :]
        return f[..., 1] if f.ndim == 3 else f

    perfect = battery.profit(actual, actual)
    lines = [
        f"Test period: {TEST_FROM} to {days.dates[-1]:%Y-%m-%d}, {len(actual)} days, "
        f"{int(scores.hours.iloc[0]):,} hours. Average price {actual.mean():.0f} EUR/MWh.\n",
        f"| Model | Error (EUR/MWh) | Error since {UNSEEN_FROM[:7]} | Range holds | Battery profit |",
        "|---|---|---|---|---|",
    ]
    for name, row in scores.iterrows():
        inside = "" if pd.isna(row.inside) else f"{float(row.inside):.0%}"
        share = battery.profit(middle(name), actual) / perfect
        lines.append(f"| {name} | {float(row.mae):.2f} | {float(row.mae_unseen):.2f} | {inside} | {share:.1%} |")
    lines.append(f"\nA battery with perfect foresight would have earned {perfect:,.0f} EUR.")
    ours = middle("ChronoRAG (both blended)")
    for other in ("Chronos-2 + weather and demand", "Regression, last 364 days"):
        lines.append("ChronoRAG error is {:.1f}% smaller than {} (95% interval {:.1f}% to {:.1f}%).".format(
            *(d := difference(ours, middle(other), actual))[:1], other, *d[1:]))
    lines.append("Similar days instead of recent days: error {:.1f}% smaller (95% interval {:.1f}% to {:.1f}%).".format(
        *difference(middle("Similar-day model (Pinecone)"), middle("Similar-day model, but on recent days"), actual)))
    lines.append(f"Average say of Chronos-2 in the blend: {weights[test - start :, 0].mean():.0%}.")
    report = "\n".join(lines)
    print("\n" + report)
    (OUTPUT / "report.md").write_text(report + "\n", encoding="utf-8")
    (OUTPUT / "forecast.svg").write_text(chart.forecast_chart(
        days.dates[-7:], forecasts["ChronoRAG (both blended)"][-7:], days.price[-7:],
        "German electricity price, EUR per MWh: each day forecast the day before"), encoding="utf-8")
    if a.max_error and float(scores.mae["ChronoRAG (both blended)"]) > a.max_error:
        sys.exit(f"the error is above the limit of {a.max_error}")


if __name__ == "__main__":
    main()
