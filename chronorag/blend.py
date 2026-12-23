"""Combines forecasters and gives honest ranges. Both learn only from days that are already over."""

import numpy as np


def blend(members: list[np.ndarray], actual: np.ndarray, warm_up: int = 28, memory: int = 56,
          sharpness: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Weighted average. A model that did well in the last weeks gets more say, hour by hour of the day.

    members: arrays of shape (days, 24). Returns the forecast and the weights, shape (days, members).
    """
    stack = np.stack(members)
    error = np.abs(stack - actual)
    forecast, weights = stack.mean(0), np.full((stack.shape[1], len(members)), 1 / len(members))
    for day in range(warm_up, stack.shape[1]):
        recent = error[:, max(0, day - memory) : day].mean((1, 2))
        weight = recent**-sharpness
        weights[day] = weight / weight.sum()
        forecast[day] = np.tensordot(weights[day], stack[:, day], 1)
    return forecast, weights


def ranges(forecast: np.ndarray, actual: np.ndarray, warm_up: int = 28, memory: int = 91) -> np.ndarray:
    """Ranges that should hold 80% of the time, from the size of recent mistakes at each hour.

    This is the idea behind conformal prediction: don't trust a model's own confidence, measure it.
    Returns shape (days, 24, 3): low, forecast, high.
    """
    miss = actual - forecast
    output = np.stack([forecast] * 3, axis=-1)
    for day in range(1, len(forecast)):
        past = miss[max(0, day - memory) : day]
        if day < warm_up:
            low, high = np.quantile(past, [0.1, 0.9])
        else:  # neighbouring hours share information
            wide = np.concatenate([np.roll(past, s, axis=1) for s in (-1, 0, 1)])
            low, high = np.quantile(wide, [0.1, 0.9], axis=0)
        output[day, :, 0] += np.minimum(low, 0)
        output[day, :, 2] += np.maximum(high, 0)
    return output
