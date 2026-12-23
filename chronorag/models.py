"""The forecasters. Each returns prices for days [start, end) using only what was known before."""

import numpy as np

from .days import Days

CONTEXT_HOURS = 2048  # about 12 weeks
LEVELS = [0.1, 0.5, 0.9]


def last_week(days: Days, start: int, end: int) -> np.ndarray:
    """Same hour one week ago. Any useful model must beat this."""
    return days.price[start - 7 : end - 7]


def regression(days: Days, start: int, end: int, window: int = 364, strength: float = 3.0) -> np.ndarray:
    """A strong classic: one ridge regression per hour, refitted every day on the past year.

    It is modelled on LEAR, a standard benchmark in electricity price research, and is often
    hard to beat. The arcsinh transform tames price spikes and also works below zero.
    """
    kinds = days.kind
    forecast = np.zeros((end - start, 24))
    for row, today in enumerate(range(start, end)):
        first = today - window
        past = days.price[first - 7 : today]
        centre, scale = np.median(past), np.median(np.abs(past - np.median(past))) * 1.4826 + 1e-9
        price = np.arcsinh((days.price - centre) / scale)
        rows = np.arange(first, today + 1)
        x = np.hstack([price[rows - 1], price[rows - 2], price[rows - 7], price[rows - 1].min(1, keepdims=True),
                       price[rows - 1].max(1, keepdims=True), days.residual[rows], days.load[rows],
                       np.eye(3)[kinds[rows]]])
        train = x[:-1]
        mean, spread = train.mean(0), train.std(0) + 1e-9
        a, b = (train - mean) / spread, price[rows[:-1]]
        gram = a.T @ a + strength * window * 0.01 * np.eye(a.shape[1])
        coefficients = np.linalg.solve(gram, a.T @ (b - b.mean(0)))
        guess = ((x[-1] - mean) / spread) @ coefficients + b.mean(0)
        forecast[row] = centre + scale * np.sinh(np.clip(guess, price[rows[:-1]].min() - 1, price[rows[:-1]].max() + 1))
    return forecast


def toto(days: Days, start: int, end: int, name: str = "Datadog/Toto-2.0-313m", batch: int = 8) -> np.ndarray:
    """Toto 2.0 (Datadog, 2026), zero-shot: it sees past prices and nothing else. Shape (days, 24, 3)."""
    import torch
    from toto2 import Toto2Model

    model = Toto2Model.from_pretrained(name).eval()
    series = days.price.reshape(-1).astype(np.float32)
    output = []
    for first in range(start, end, batch):
        chunk = range(first, min(first + batch, end))
        target = torch.tensor(np.stack([series[d * 24 - CONTEXT_HOURS : d * 24] for d in chunk]))[:, None]
        with torch.inference_mode():
            q = model.forecast({"target": target, "target_mask": torch.ones_like(target, dtype=torch.bool),
                                "series_ids": torch.zeros(len(chunk), 1, dtype=torch.long)}, horizon=24)
        output.append(q[[0, 4, 8], :, 0, :24].permute(1, 2, 0).float().numpy())
    return np.concatenate(output)


def chronos(days: Days, start: int, end: int, known: dict[str, np.ndarray] | None = None,
            name: str = "amazon/chronos-2", batch: int = 16) -> np.ndarray:
    """Chronos-2 (Amazon), zero-shot. `known` holds series that are known a day ahead. Shape (days, 24, 3)."""
    import torch
    from chronos import Chronos2Pipeline

    model = Chronos2Pipeline.from_pretrained(name, device_map="cpu", dtype=torch.float32)
    flat = {k: v.reshape(-1).astype(np.float32) for k, v in (known or {}).items()}
    series = days.price.reshape(-1).astype(np.float32)
    output = []
    for first in range(start, end, batch):
        inputs = []
        for d in range(first, min(first + batch, end)):
            now, past = d * 24, slice(d * 24 - CONTEXT_HOURS, d * 24)
            item = {"target": series[past]}
            if flat:
                item["past_covariates"] = {k: v[past] for k, v in flat.items()}
                item["future_covariates"] = {k: v[now : now + 24] for k, v in flat.items()}
            inputs.append(item)
        quantiles, _ = model.predict_quantiles(inputs, prediction_length=24, quantile_levels=LEVELS)
        output.append(np.stack([q[0].float().numpy() for q in quantiles]))
    return np.concatenate(output)
