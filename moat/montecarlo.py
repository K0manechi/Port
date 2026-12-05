"""Monte Carlo: how else the backtest could have gone.

1. Block bootstrap. The backtest's months are cut into blocks of a year and
   drawn again at random, with replacement, to build thousands of 10-year paths.
   Blocks keep the runs of good and bad months that single months would lose.
   The strategy, the universe and TOPIX are drawn together, month by month, so
   their relation holds. This asks: if the future looks like these years in
   another order, how bad could the drawdown get, and how often does the
   strategy trail TOPIX over 1, 3, 5 and 10 years?

2. Random portfolios. At every rebalance, as many names as the strategy held
   are drawn at random from the companies the screen ranked, with the same
   weights, costs and holding rules. If the screen's picks don't beat most of
   these, its record is luck, the universe, or both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import Backtest, backtest_cfg, ranked, simulate
from .config import Config

PCTS = (5, 25, 50, 75, 95)


def block_indices(n_obs: int, n_paths: int, horizon: int, block: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Row numbers for n_paths circular block-bootstrap paths of length horizon."""
    block = max(1, min(block, n_obs))
    n_blocks = -(-horizon // block)
    starts = rng.integers(0, n_obs, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_obs
    return idx.reshape(n_paths, n_blocks * block)[:, :horizon]


def path_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x: paths x months of returns. (CAGR, max drawdown, growth curve) per path."""
    growth = np.cumprod(1 + x, axis=1)
    peak = np.maximum.accumulate(np.maximum(growth, 1.0), axis=1)
    maxdd = (growth / peak - 1).min(axis=1)
    cagr = growth[:, -1] ** (12 / x.shape[1]) - 1
    return cagr, maxdd, growth


def sharpe_ratios(x: np.ndarray, rf: float = 0.0, annual: bool = True) -> np.ndarray:
    """Sharpe ratio of each column of monthly returns. 0 where a column never moves."""
    rf_m = (1 + rf) ** (1 / 12) - 1
    sd = x.std(axis=0, ddof=1)
    sr = np.where(sd > 1e-12, (x.mean(axis=0) - rf_m) / np.where(sd > 1e-12, sd, 1.0), 0.0)
    return sr * np.sqrt(12) if annual else sr


def bootstrap(returns: pd.DataFrame, cfg: Config, rng: np.random.Generator) -> dict:
    """returns: monthly, one column per series. Months with any gap are left out."""
    R = returns.dropna()
    h = cfg.mc_horizon_years * 12
    idx = block_indices(len(R), cfg.mc_paths, h, cfg.mc_block_months, rng)
    X = R.to_numpy()[idx]                       # paths x months x series
    rows = []
    growth = {}
    for j, col in enumerate(R.columns):
        cagr, maxdd, g = path_stats(X[:, :, j])
        growth[col] = g
        rows.append({"series": col,
                     **{f"cagr_p{p}": np.percentile(cagr, p) for p in PCTS},
                     "max_dd_median": np.median(maxdd), "max_dd_p5": np.percentile(maxdd, 5),
                     "p_dd_30": (maxdd <= -0.30).mean(), "p_dd_50": (maxdd <= -0.50).mean(),
                     "p_loss": (g[:, -1] < 1).mean(),
                     "end_value_median": cfg.capital * np.median(g[:, -1]),
                     "end_value_p5": cfg.capital * np.percentile(g[:, -1], 5)})
    behind = []
    for years in (1, 3, 5, 10, cfg.mc_horizon_years):
        m = years * 12
        if m > h or any(b["years"] == years for b in behind):
            continue
        row = {"years": years}
        for other in ("benchmark", "universe"):
            if other in growth and "strategy" in growth:
                row[f"p_behind_{other}"] = (growth["strategy"][:, m - 1] < growth[other][:, m - 1]).mean()
        behind.append(row)
    return {"table": pd.DataFrame(rows), "behind": pd.DataFrame(behind),
            "strategy_paths": X[:, :, list(R.columns).index("strategy")], "months": len(R)}


def random_portfolios(b: Backtest, cfg: Config, rng: np.random.Generator) -> dict:
    """The strategy's name count and weights at each rebalance, names drawn at random."""
    h, bt, n = b.history, backtest_cfg(cfg), cfg.mc_random_portfolios
    pools, sizes = [], []
    for day, sw in zip(h.rebalances, b.weights):
        pool = ranked(h.screens[day], bt)["code"]
        px = h.prices.loc[day].reindex(pool)
        pools.append(pool[px.notna().to_numpy()].to_numpy())
        sizes.append((min(len(sw), len(pools[-1])), float(sw.iloc[0]) if len(sw) else 0.0))

    def weights_at(k: int) -> pd.DataFrame:
        pool, (size, wt) = pools[k], sizes[k]
        if size == 0:
            return pd.DataFrame(index=range(n))
        pick = np.argsort(rng.random((n, len(pool))), axis=1)[:, :size]
        m = np.zeros((n, len(pool)))
        np.put_along_axis(m, pick, wt, axis=1)
        return pd.DataFrame(m, index=range(n), columns=pool)

    rets, _ = simulate(h.prices, h.rebalances, weights_at, cfg.bt_cost_bp)
    months = len(rets)
    cagr = (1 + rets).prod().to_numpy() ** (12 / months) - 1
    sharpe = sharpe_ratios(rets.to_numpy(), cfg.bt_rf)
    s = b.stats.loc["strategy"]
    return {
        "n": n, "cagr": cagr, "sharpe": sharpe,
        "strategy_cagr": s["cagr"], "strategy_sharpe": s["sharpe"],
        "beaten": (cagr < s["cagr"]).mean(),
        "p_value": (1 + (cagr >= s["cagr"]).sum()) / (n + 1),
        "beaten_sharpe": (sharpe < s["sharpe"]).mean(),
        "p_value_sharpe": (1 + (sharpe >= s["sharpe"]).sum()) / (n + 1),
        **{f"cagr_p{p}": np.percentile(cagr, p) for p in PCTS},
    }
