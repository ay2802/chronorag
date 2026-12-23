"""Downloads hourly German electricity prices and the forecasts that were known the day before.

    python -m chronorag.download 2023-01-01 2026-12-20

Source: Bundesnetzagentur | SMARD.de via api.energy-charts.info (Fraunhofer ISE), CC BY 4.0.
"""

import sys
import time
from pathlib import Path

import httpx
import pandas as pd

API = "https://api.energy-charts.info"
FILE = Path(__file__).parent.parent / "data" / "germany.csv.gz"
# What a trader can look up the day before: demand, and how much sun and wind to expect
FORECASTS = {"load": "load_mw", "solar": "solar_mw", "wind_onshore": "wind_on_mw", "wind_offshore": "wind_off_mw"}


def get(path: str, **params) -> dict:
    """The service allows about 2 requests a minute, so be patient and do what it asks."""
    for _ in range(12):
        reply = httpx.get(f"{API}/{path}", params=params, timeout=120, follow_redirects=True)
        if reply.status_code not in (429, 500, 502, 503, 504):
            reply.raise_for_status()
            return reply.json()
        time.sleep(min(float(reply.headers.get("Retry-After", 35)), 120))
    raise SystemExit(f"{path} is still busy; try again later")


def hourly(times: list[int], values: list) -> pd.Series:
    """Quarter-hour values (used since October 2025) are averaged to hours."""
    index = pd.to_datetime(times, unit="s", utc=True)
    return pd.Series(pd.to_numeric(values, errors="coerce"), index=index, dtype=float).resample("h").mean()


def download(start: str, end: str) -> pd.DataFrame:
    columns: dict[str, list[pd.Series]] = {name: [] for name in ("price", *FORECASTS.values())}
    for year in range(int(start[:4]), int(end[:4]) + 1):
        span = {"start": max(start, f"{year}-01-01"), "end": min(end, f"{year}-12-31")}
        body = get("price", bzn="DE-LU", **span)
        if "CC BY" not in body.get("license_info", ""):
            raise SystemExit(f"unexpected licence: {body.get('license_info')}")
        columns["price"].append(hourly(body["unix_seconds"], body["price"]))
        print(year, "price", len(columns["price"][-1]), flush=True)
        for kind, name in FORECASTS.items():
            body = get("public_power_forecast", country="de", production_type=kind, forecast_type="day-ahead", **span)
            values = body.get("forecast_values") or next(v for k, v in body.items()
                                                         if isinstance(v, list) and k != "unix_seconds")
            columns[name].append(hourly(body["unix_seconds"], values))
            print(year, name, len(columns[name][-1]), flush=True)
    table = pd.DataFrame({k: pd.concat(v).groupby(level=0).mean() for k, v in columns.items()})
    table.index.name = "ts_utc"
    return table[table["price"].notna()].round(2)


if __name__ == "__main__":
    data = download(*sys.argv[1:3])
    FILE.parent.mkdir(exist_ok=True)
    data.to_csv(FILE)
    print(data.describe().round(1).to_string(), "\nmissing:", data.isna().sum().to_dict(), data.index[[0, -1]].tolist())
