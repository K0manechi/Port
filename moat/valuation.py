"""Step 3: reverse DCF. What growth does today's price assume?"""

from __future__ import annotations

import math


def dcf_value(fcf0: float, g: float, r: float, gt: float, years: int) -> float:
    """Value of FCF growing at g for `years`, then at gt forever, discounted at r."""
    pv, f = 0.0, fcf0
    for t in range(1, years + 1):
        f *= 1 + g
        pv += f / (1 + r) ** t
    return pv + f * (1 + gt) / (r - gt) / (1 + r) ** years


def implied_growth(ev: float, fcf0: float, r: float, gt: float, years: int = 10,
                   lo: float = -0.50, hi: float = 1.00) -> float:
    """The 10-year growth rate that makes the DCF equal EV.

    NaN when FCF or EV isn't positive: no growth rate explains the price.
    Clipped to [lo, hi] when the answer lies outside.
    """
    if r <= gt:
        raise ValueError("discount rate must be above terminal growth")
    if not (fcf0 > 0 and ev > 0) or any(map(math.isnan, (ev, fcf0))):
        return float("nan")
    if dcf_value(fcf0, lo, r, gt, years) >= ev:
        return lo
    if dcf_value(fcf0, hi, r, gt, years) <= ev:
        return hi
    for _ in range(200):
        mid = (lo + hi) / 2
        if dcf_value(fcf0, mid, r, gt, years) < ev:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
