"""Retrieval: find past days that looked like tomorrow, and see what prices did then.

Each day becomes a vector of what was known the evening before: tomorrow's expected demand,
sun and wind, and the shape of recent prices. Similar vectors mean similar days. The filter
`day_number < today` makes it impossible to look into the future.
"""

import numpy as np

from .days import Days

WEIGHTS = {"residual": 1.0, "solar": 0.5, "wind": 0.5, "yesterday": 0.5, "season": 0.5}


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
        {"id": date_id(date), "values": vectors[i].tolist(),
         "metadata": {"day_number": i, "kind": int(kinds[i]), "date": f"{date:%Y-%m-%d}"}}
        for i, date in enumerate(days.dates)
        if i >= 28  # earlier days don't have enough history for a fair vector
    ])


def date_id(date) -> str:
    return f"DE-{date:%Y-%m-%d}"


def similar_days(index, days: Days, vectors: np.ndarray, today: int, k: int, kinds: list[int]) -> list[tuple]:
    """The k most similar days before `today`, as (position, distance), closest first."""
    position = {date_id(date): i for i, date in enumerate(days.dates)}
    return [(position[key], distance) for key, distance in index.query(vectors[today], k, today, kinds)]


def closeness(found: list[tuple]) -> np.ndarray:
    """Turns distances into weights: the closest days count most."""
    distance = np.array([d for _, d in found])
    return np.exp(-distance / (np.median(distance) + 1e-9))


def analog_forecast(index, days: Days, vectors: np.ndarray, start: int, end: int, k: int = 12) -> np.ndarray:
    """The simplest use of retrieval: average what prices did on the most similar days, moved to today's level."""
    level, spread, kinds = recent_level(days), recent_spread(days), days.kind
    shapes = (days.price - level) / spread
    forecast = np.zeros((end - start, 24))
    for row, today in enumerate(range(start, end)):
        # Weekends and holidays share one pool, because there are few holidays to learn from
        found = similar_days(index, days, vectors, today, k, [0] if kinds[today] == 0 else [1, 2])
        weight = closeness(found)
        shape = (weight[:, None] * shapes[[i for i, _ in found]]).sum(0) / weight.sum()
        forecast[row] = level[today] + spread[today] * shape
    return forecast


def similar_day_regression(index, days: Days, vectors: np.ndarray, start: int, end: int, k: int = 150,
                           strength: float = 30.0, forget: float = 1.5, recent_only: bool = False) -> np.ndarray:
    """The strong use of retrieval: every day, train a new small model on the k most similar past days.

    A windy Sunday in May is forecast by a model that has mostly seen windy, sunny, quiet days.
    `recent_only` trains the same model on the last k days instead. It exists to measure what
    retrieval really adds, because everything else is equal.
    """
    level, spread, kinds = recent_level(days), recent_spread(days), days.kind
    flags = np.eye(3)[kinds]
    residual = (days.residual - days.residual[:start].mean(0)) / days.residual[:start].std()
    load = (days.load - days.load[:start].mean(0)) / days.load[:start].std()
    forecast = np.zeros((end - start, 24))
    for row, today in enumerate(range(start, end)):
        if recent_only:
            found = [(i, 1.0) for i in range(today - k, today)]
        else:
            found = similar_days(index, days, vectors, today, k, [0, 1, 2])
        found = [(i, d) for i, d in found if i >= 35]
        past = np.array([i for i, _ in found])
        weight = closeness(found) * np.exp(-forget * (today - past) / 365)  # older days fade out
        weight /= weight.mean()

        def relative(of_day, to_day):
            return np.arcsinh((days.price[of_day] - level[to_day]) / spread[to_day])

        rows = np.append(past, today)
        x = np.hstack([relative(rows - 1, rows), relative(rows - 2, rows), relative(rows - 7, rows),
                       residual[rows], load[rows], flags[rows], level[rows] / 100])
        guess = weighted_ridge(x[:-1], relative(past, past), weight, x[-1], strength)
        forecast[row] = level[today] + spread[today] * np.sinh(np.clip(guess, -4, 4))
    return forecast


def weighted_ridge(x, y, weight, new, strength: float) -> np.ndarray:
    w = weight[:, None]
    centre = (w * x).mean(0)
    scale = np.sqrt((w * (x - centre) ** 2).mean(0)) + 1e-6
    x, target = (x - centre) / scale, (w * y).mean(0)
    gram = x.T @ (w * x) + strength * 0.01 * len(x) * np.eye(x.shape[1])
    return ((new - centre) / scale) @ np.linalg.solve(gram, x.T @ (w * (y - target))) + target
