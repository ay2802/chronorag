from pathlib import Path

import numpy as np
import pytest

from chronorag import battery, blend, models, retrieve, warehouse
from chronorag.days import from_table
from chronorag.vectors import LocalIndex

CSV = Path(__file__).parent.parent / "data" / "germany.csv.gz"


@pytest.fixture(scope="module")
def conn():
    connection = warehouse.connect()
    warehouse.load_raw(connection, CSV)
    return connection


@pytest.fixture(scope="module")
def days(conn):
    return from_table(warehouse.query(conn, "select * from mart.hours"))


@pytest.fixture(scope="module")
def filled(days):
    vectors = retrieve.make_vectors(days, 900)
    index = LocalIndex(vectors.shape[1])
    retrieve.fill_index(index, days, vectors)
    return index, vectors


def test_every_day_has_24_hours(conn):
    odd = warehouse.query(conn, "select day from mart.hours group by day having count(*) <> 24 or count(price) <> 24")
    assert odd.empty


def test_clock_changes(conn):
    raw = "select avg(price) p from raw.hourly where ts_utc in ('2026-10-25 00:00:00', '2026-10-25 01:00:00')"
    autumn = warehouse.query(conn, "select price from mart.hours where day = '2026-10-25' and hour = 2")
    assert float(autumn.price[0]) == pytest.approx(float(warehouse.query(conn, raw).p[0]))
    spring = warehouse.query(conn, "select price from mart.hours where day = '2026-03-29' and hour in (1, 2, 3) "
                                   "order by hour").price.astype(float)
    assert spring[1] == pytest.approx((spring[0] + spring[2]) / 2)


def test_loading_twice_does_not_duplicate(conn):
    before = warehouse.query(conn, "select count(*) n from raw.hourly").n[0]
    warehouse.load_raw(conn, CSV)
    assert warehouse.query(conn, "select count(*) n from raw.hourly").n[0] == before


def test_retrieval_never_looks_ahead(days, filled):
    index, vectors = filled
    for today in range(1000, 1060):
        found = retrieve.similar_days(index, days, vectors, today, 8, [1, 2])
        assert len(found) == 8
        assert all(past < today and days.kind[past] in (1, 2) for past, _ in found)


@pytest.mark.parametrize("name", ["analog_forecast", "similar_day_regression", "regression", "last_week"])
def test_changing_the_future_changes_nothing(days, name):
    """The strictest leak test: scramble all prices from day 1000 on, and forecast day 1000 again."""
    def run(history):
        if hasattr(models, name):
            return getattr(models, name)(history, 1000, 1001)
        vectors = retrieve.make_vectors(history, 900)
        index = LocalIndex(vectors.shape[1])
        retrieve.fill_index(index, history, vectors)
        return getattr(retrieve, name)(index, history, vectors, 1000, 1001)

    price = days.price.copy()
    price[1000:] = np.random.default_rng(0).normal(500, 300, price[1000:].shape)
    changed = type(days)(days.dates, price, days.load, days.solar, days.wind)
    np.testing.assert_allclose(run(days), run(changed))


def test_blend_trusts_the_better_model_and_uses_only_the_past():
    rng = np.random.default_rng(1)
    actual = rng.normal(100, 20, (120, 24))
    good, bad = actual + rng.normal(0, 2, actual.shape), actual + rng.normal(0, 20, actual.shape)
    forecast, weights = blend.blend([good, bad], actual)
    assert weights[-1, 0] > 0.95
    changed = actual.copy()
    changed[80:] += 1000
    np.testing.assert_allclose(blend.blend([good, bad], changed)[0][:81], forecast[:81])


def test_ranges_hold_about_80_percent():
    rng = np.random.default_rng(2)
    actual = rng.normal(0, 10, (400, 24))
    r = blend.ranges(np.zeros_like(actual), actual)
    inside = (actual >= r[..., 0]) & (actual <= r[..., 2])
    assert 0.77 < inside[100:].mean() < 0.83


def test_battery():
    prices = np.full(24, 50.0)
    prices[2:4], prices[18:20] = 10, 100
    assert battery.best_plan(prices) == (slice(2, 4), slice(18, 20))
    assert battery.profit(prices[None], prices[None]) == pytest.approx(0.88 * 200 - 20)
    assert battery.best_plan(np.full(24, 50.0)) is None  # losses would cost more than it earns
    assert battery.best_plan(np.linspace(100, 10, 24)) is None  # can't sell before buying


def test_local_index_replaces_by_id():
    index = LocalIndex(2)
    for x in (0.0, 5.0):
        index.upsert([{"id": "a", "values": [x, 0], "metadata": {"day_number": 1, "kind": 0}}])
    assert index.query([5, 0], 3, before=2, kinds=[0]) == [("a", 0.0)]
    assert index.query([5, 0], 3, before=1, kinds=[0]) == []
