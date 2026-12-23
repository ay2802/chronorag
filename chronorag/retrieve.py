"""Retrieval: find past days that looked like tomorrow, and see what prices did then.

Each day becomes a vector of what was known the evening before: tomorrow's expected demand,
sun and wind, and the shape of recent prices. Similar vectors mean similar days. The filter
`day_number < today` makes it impossible to look into the future.
"""

from dataclasses import dataclass

import numpy as np

from .days import Days

WEIGHTS = {"residual": 1.0, "solar": 0.5, "wind": 0.5, "yesterday": 0.5, "season": 0.5}


@dataclass
class Analogs:
    forecast: np.ndarray  # (days, 24)
    neighbours: list[list[tuple[int, float]]]  # for each day: (position of the past day, distance)


def make_vectors(days: Days, fit_until: int) -> np.ndarray:
    """Scaling uses only days before `fit_until`, so nothing leaks from the evaluation period."""
    level = recent_level(days)
    spread = recent_spread(days)
    angle = 2 * np.pi * days.dates.dayofyear.to_numpy() / 365.25
    yesterday = np.vstack([days.price[:1], days.price[:-1]])
    blocks = {
        "residual": days.residual,
        "solar": days.solar,
        "wind": days.wind,
        "yesterday": (yesterday - level) / spread,
        "season": np.column_stack([np.sin(angle), np.cos(angle)]),
    }
    parts = []
    for name, block in blocks.items():
        known = block[7:fit_until]
        scaled = (block - known.mean(0)) / (known.std() + 1e-9)
        parts.append(WEIGHTS[name] * scaled / np.sqrt(block.shape[1]))
    return np.hstack(parts).astype(np.float32)


def recent_level(days: Days) -> np.ndarray:
    """Average price of the 7 days before each day. Shape (days, 1)."""
    daily = days.price.mean(1)
    total = np.concatenate([[0], np.cumsum(daily)])
    return np.array([(total[i] - total[max(0, i - 7)]) / min(i, 7) if i else daily[0]
                     for i in range(len(daily))])[:, None]


def recent_spread(days: Days) -> np.ndarray:
    """How much prices moved within the last 28 days, never below 10 EUR."""
    return np.array([max(10.0, days.price[max(0, i - 28) : i].std()) if i else 50.0
                     for i in range(len(days.price))])[:, None]


def fill_index(index, days: Days, vectors: np.ndarray) -> None:
    kinds = days.kind
    index.upsert([
        {"id": f"DE-{date:%Y-%m-%d}", "values": vectors[i].tolist(),
         "metadata": {"day_number": i, "kind": int(kinds[i]), "date": f"{date:%Y-%m-%d}"}}
        for i, date in enumerate(days.dates)
        if i >= 28  # earlier days don't have enough history for a fair vector
    ])


def analog_forecast(index, days: Days, vectors: np.ndarray, start: int, end: int, k: int) -> Analogs:
    """Prices of the k most similar past days, moved to today's price level, closest days count most."""
    position = {f"DE-{date:%Y-%m-%d}": i for i, date in enumerate(days.dates)}
    level, spread, kinds = recent_level(days), recent_spread(days), days.kind
    shapes = (days.price - level) / spread
    forecast, neighbours = np.zeros((end - start, 24)), []
    for row, today in enumerate(range(start, end)):
        # On weekends and holidays look at both kinds of quiet day: there are few holidays to learn from
        allowed = [0] if kinds[today] == 0 else [1, 2]
        found = [(position[key], d) for key, d in index.query(vectors[today], k, today, allowed)]
        weight = np.exp(-np.array([d for _, d in found]) / (np.median([d for _, d in found]) + 1e-9))
        shape = (weight[:, None] * shapes[[i for i, _ in found]]).sum(0) / weight.sum()
        forecast[row] = level[today] + spread[today] * shape
        neighbours.append(found)
    return Analogs(forecast, neighbours)
