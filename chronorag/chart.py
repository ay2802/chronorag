"""Draws the README picture as a plain SVG: last test week, forecast range and most similar past days."""

import numpy as np

W, H, LEFT, TOP, BOTTOM = 960, 360, 56, 64, 40


def forecast_chart(dates, ranges: np.ndarray, actual: np.ndarray, title: str) -> str:
    low, mid, high, real = (x.reshape(-1) for x in (ranges[..., 0], ranges[..., 1], ranges[..., 2], actual))
    top, bottom = max(high.max(), real.max()) * 1.05, min(low.min(), real.min(), 0)
    x = np.linspace(LEFT, W - 16, len(real))

    def y(value):
        return TOP + (top - value) / (top - bottom) * (H - TOP - BOTTOM)

    def points(values, xs=x):
        return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, y(values), strict=True))

    step = next(s for s in (10, 20, 25, 50, 100, 200, 500) if (top - bottom) / s <= 7)
    ticks = [t for t in range(int(np.ceil(bottom / step)) * step, int(top) + 1, step)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui,sans-serif" '
        f'font-size="13" role="img" aria-label="{title}"><rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{LEFT}" y="24" font-size="16" font-weight="600" fill="#1d2733">{title}</text>',
        f'<g fill="#1d2733"><rect x="{LEFT}" y="39" width="18" height="3" fill="#1d2733"/><text x="{LEFT + 24}" y="45">'
        f'Actual</text><rect x="{LEFT + 90}" y="39" width="18" height="3" fill="#d1495b"/><text x="{LEFT + 114}" y="45">'
        f'Forecast</text><rect x="{LEFT + 192}" y="34" width="18" height="12" fill="#f3c9cf"/>'
        f'<text x="{LEFT + 216}" y="45">80% range</text></g>',
    ]
    for t in ticks:
        parts.append(f'<line x1="{LEFT}" x2="{W - 16}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="#e3e7ec"/>'
                     f'<text x="{LEFT - 8}" y="{y(t) + 4:.1f}" text-anchor="end" fill="#5b6876">{t}</text>')
    for i, date in enumerate(dates):
        parts.append(f'<text x="{x[min(i * 24 + 12, len(x) - 1)]:.1f}" y="{H - 14}" text-anchor="middle" '
                     f'fill="#5b6876">{date:%a %d %b}</text>')
    parts += [
        f'<polygon points="{points(high)} {points(low[::-1], x[::-1])}" fill="#f3c9cf"/>',
        f'<polyline points="{points(real)}" fill="none" stroke="#1d2733" stroke-width="2"/>',
        f'<polyline points="{points(mid)}" fill="none" stroke="#d1495b" stroke-width="2"/></svg>',
    ]
    return "\n".join(parts)
