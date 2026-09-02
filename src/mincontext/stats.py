"""Interval estimates for reproduction rates.

A bare fraction is not a reportable number. ``17/20`` and ``85/100`` are both "85%" and mean
very different things about whether a reproducer is reliable, so every rate this tool prints
carries a Wilson score interval next to it.
"""

from __future__ import annotations

import math

# 95% two-sided normal quantile. Kept as a constant so callers cannot silently pass a
# different confidence level and still have the output say "95% CI".
Z_95: float = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it behaves sensibly at the extremes,
    which is exactly where reproduction rates live: ``10/10`` gives ``[0.7225, 1.0]``
    rather than the degenerate ``[1.0, 1.0]`` the Wald interval produces.

    Returns ``(low, high)``, both clamped to ``[0.0, 1.0]``.
    """
    if trials < 0:
        raise ValueError("trials must not be negative")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    if trials == 0:
        return (0.0, 1.0)

    n = float(trials)
    p_hat = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = (p_hat + z2 / (2.0 * n)) / denominator
    margin = (z / denominator) * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n))
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def format_rate(successes: int, trials: int, z: float = Z_95) -> str:
    """Render a rate the only way this project is allowed to render one.

    ``format_rate(17, 20)`` -> ``'17/20 (85%, 95% CI [64%, 95%])'``
    """
    if trials == 0:
        return "0/0 (no trials)"
    low, high = wilson_interval(successes, trials, z)
    pct = round(100.0 * successes / trials)
    return f"{successes}/{trials} ({pct}%, 95% CI [{round(low * 100)}%, {round(high * 100)}%])"
