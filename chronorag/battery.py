"""What is a better forecast worth? A small battery buys cheap hours and sells expensive ones."""

import numpy as np

EFFICIENCY = 0.88  # share of the energy that comes back out


def best_plan(prices: np.ndarray) -> tuple[slice, slice] | None:
    """The best 2 hours in a row to charge and the best 2 later hours to discharge, or None to stay idle."""
    pair = prices[:-1] + prices[1:]
    best, plan = 0.0, None
    for buy in range(len(pair) - 2):
        sell = buy + 2 + int(np.argmax(pair[buy + 2 :]))
        gain = EFFICIENCY * pair[sell] - pair[buy]
        if gain > best:
            best, plan = gain, (slice(buy, buy + 2), slice(sell, sell + 2))
    return plan


def profit(forecast: np.ndarray, actual: np.ndarray) -> float:
    """EUR earned by a 1 MW / 2 MWh battery that plans with `forecast` and is paid `actual` prices."""
    total = 0.0
    for guess, real in zip(forecast, actual, strict=True):
        plan = best_plan(guess)
        if plan:
            total += EFFICIENCY * real[plan[1]].sum() - real[plan[0]].sum()
    return total
