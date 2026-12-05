"""Kelly criterion: how much of your capital the strategy deserves.

Kelly picks the share f of capital to put in the strategy (the rest in cash)
that makes wealth grow fastest over many years: it maximises the average of
log(1 + f * r + (1 - f) * cash rate) over the backtest's months. Above f = 1
the extra is borrowed, at the cash rate plus kelly_borrow_spread.

Full Kelly is too much in practice. It assumes the backtest's average return
is the true one, and it is only an estimate: a bit too high and full Kelly
overbets badly. So the recommendation is cut twice:

- estimation error: the Kelly fraction is re-estimated on thousands of
  bootstrap resamples of the months, and the lower quartile (kelly_quantile)
  is used instead of the point estimate
- drawdowns: that is halved (kelly_fraction), which keeps about three
  quarters of full Kelly's growth with far shallower drawdowns
- no margin: capped at kelly_max (1.0)

Kelly is computed for the whole strategy, not for each stock. Ten stocks'
expected returns can't be estimated well enough to size them one by one. The
strategy's months already include how its names moved together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .montecarlo import block_indices, path_stats

F_MAX = 10.0


def growth_rate(r: np.ndarray, f: float, rf_m: float, borrow_m: float) -> float:
    """Average log growth per month of putting f in the strategy."""
    rate = rf_m if f <= 1 else borrow_m
    x = 1 + f * r + (1 - f) * rate
    return float(np.log(x).mean()) if (x > 0).all() else float("-inf")


def _solve(r: np.ndarray, rate: float, lo: float, hi: float) -> np.ndarray:
    """Per row of r: the f in [lo, hi] maximising mean log(1 + rate + f (r - rate))."""
    x = r - rate
    with np.errstate(divide="ignore"):
        room = np.where(x < 0, (1 + rate) / np.where(x < 0, -x, 1.0), np.inf).min(axis=1)
    hi_b = np.maximum(np.minimum(hi, 0.999 * room), lo)
    lo_b = np.full(len(r), lo, dtype=float)

    def slope(f):
        return (x / (1 + rate + f[:, None] * x)).mean(axis=1)

    a, b = lo_b.copy(), hi_b.copy()
    for _ in range(60):
        mid = (a + b) / 2
        up = slope(mid) > 0
        a, b = np.where(up, mid, a), np.where(up, b, mid)
    f = (a + b) / 2
    f = np.where(slope(lo_b) <= 0, lo_b, f)
    return np.where(slope(hi_b) >= 0, hi_b, f)


def kelly_fraction(r, rf_m: float = 0.0, borrow_m: float = 0.0, f_max: float = F_MAX) -> np.ndarray:
    """Growth-optimal share of capital for each row of monthly returns r (1-D: one answer)."""
    r = np.atleast_2d(np.asarray(r, dtype=float))
    f1 = _solve(r, rf_m, 0.0, 1.0)
    f2 = _solve(r, max(borrow_m, rf_m), 1.0, f_max)
    return np.where(f1 < 1.0 - 1e-9, f1, f2)


def levered(x: np.ndarray, f: float, rf_m: float, borrow_m: float) -> np.ndarray:
    return f * x + (1 - f) * (rf_m if f <= 1 else borrow_m)


def kelly(returns: pd.Series, paths: np.ndarray, cfg: Config, rng: np.random.Generator) -> dict:
    """returns: the strategy's monthly returns. paths: Monte Carlo paths of them (paths x months)."""
    r = returns.dropna().to_numpy(dtype=float)
    rf_m = (1 + cfg.bt_rf) ** (1 / 12) - 1
    borrow_m = (1 + cfg.bt_rf + cfg.kelly_borrow_spread) ** (1 / 12) - 1
    point = float(kelly_fraction(r, rf_m, borrow_m)[0])
    var = r.var(ddof=1)
    simple = (r.mean() - rf_m) / var if var > 0 else float("nan")

    idx = block_indices(len(r), 2000, len(r), cfg.mc_block_months, rng)
    boot = kelly_fraction(r[idx], rf_m, borrow_m)
    q = {p: float(np.percentile(boot, p)) for p in (5, 25, 50, 75, 95)}
    planned = float(np.percentile(boot, cfg.kelly_quantile * 100))
    rec = float(min(max(cfg.kelly_fraction * planned, 0.0), cfg.kelly_max))
    per_name = min(1.0 / cfg.target_names, cfg.max_weight)

    fracs = sorted({0.25, 0.5, 1.0, round(rec, 4), round(point, 4)} - {0.0})
    rows = []
    for f in fracs:
        cagr, maxdd, g = path_stats(levered(paths, f, rf_m, borrow_m))
        rows.append({"share_of_capital": f,
                     "label": " / ".join(lbl for lbl, v in (("recommended", rec), ("full Kelly", point))
                                         if abs(v - f) < 5e-5),
                     "cagr_p5": np.percentile(cagr, 5), "cagr_median": np.median(cagr),
                     "max_dd_median": np.median(maxdd), "p_dd_50": (maxdd <= -0.5).mean(),
                     "p_loss": (g[:, -1] < 1).mean()})
    return {"point": point, "simple": simple, "boot": q, "planned": planned, "recommended": rec,
            "per_name": rec * per_name, "per_name_full": per_name, "table": pd.DataFrame(rows),
            "growth_full": growth_rate(r, point, rf_m, borrow_m) * 12,
            "growth_rec": growth_rate(r, rec, rf_m, borrow_m) * 12}
