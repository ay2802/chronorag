"""Holds the history as arrays with one row per day and one column per hour."""

from dataclasses import dataclass

import holidays
import numpy as np
import pandas as pd


@dataclass
class Days:
    dates: pd.DatetimeIndex
    price: np.ndarray  # every array has the shape (days, 24)
    load: np.ndarray
    solar: np.ndarray
    wind: np.ndarray

    @property
    def residual(self) -> np.ndarray:
        """Demand that sun and wind can't cover. Gas and coal plants fill it and set the price."""
        return self.load - self.solar - self.wind

    @property
    def kind(self) -> np.ndarray:
        """0 = working day, 1 = Saturday, 2 = Sunday or national holiday."""
        off = holidays.Germany(years=range(self.dates[0].year, self.dates[-1].year + 1))
        return np.array([2 if d.weekday() == 6 or d.date() in off else int(d.weekday() == 5) for d in self.dates])

    def index(self, day: str) -> int:
        """Position of the first date on or after `day`."""
        return int(self.dates.searchsorted(pd.Timestamp(day)))


def from_table(hours: pd.DataFrame) -> Days:
    hours = hours.sort_values(["day", "hour"])
    dates = pd.DatetimeIndex(pd.to_datetime(hours["day"].unique()))
    expected = pd.date_range(dates[0], dates[-1])
    if len(hours) != 24 * len(dates) or not dates.equals(expected):
        raise ValueError("the history has missing hours or days")
    return Days(dates, *(hours[c].to_numpy(float).reshape(-1, 24)
                         for c in ("price", "load_mw", "solar_mw", "wind_mw")))
