"""Overfitting checks: did the thresholds just get lucky?

1. Grid. Every combination of the thresholds in cfg.of_grid is backtested on
   the same history (729 by default). One table moves one threshold at a time
   from the live setting; a robust screen shouldn't hinge on any one of them.

2. Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado and
   Zhu, 2015), by combinatorially symmetric cross-validation. The months are cut
   into blocks. For every way of picking half the blocks, the variant with the
   best Sharpe on that half is found, then ranked on the other half. PBO is how
   often that in-sample winner lands in the bottom half out of sample. Around
   0.5 means picking the best backtest is no better than picking at random.

3. Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014). The best of many
   tries has a high Sharpe by luck alone. The DSR is the probability that the
   true Sharpe is above zero once that luck, the track length, skew and fat
   tails are allowed for. The grid's variants are highly correlated, so the
   number of tries is also given as an effective number of independent ones.

None of this covers the choices made before the grid: the live thresholds
were set in 2026 by someone who had lived through 2016 to 2026.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .backtest import History, backtest_cfg, perf, ranked, simulate
from .config import Config
from .montecarlo import sharpe_ratios
from .screen import RULE_FIELDS, rule_result

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


# ---------------------------------------------------------------- grid

GRID_EXTRA = ("target_names", "max_weight")   # portfolio settings the grid may vary too


def grid_variants(cfg: Config) -> list[dict]:
    """Every combination in cfg.of_grid. The live setting comes first.

    Only rule thresholds and the portfolio settings can be varied: the metrics
    are computed once per date, so a field that changes them (min_years,
    roic_floor, the liquidity floor...) would have no effect here.
    """
    allowed = {f for fields in RULE_FIELDS.values() for f in fields} | set(GRID_EXTRA)
    bad = sorted(set(cfg.of_grid) - allowed)
    if bad:
        raise ValueError(f"of_grid can't vary {bad}: only rule thresholds and {GRID_EXTRA}")
    keys = list(cfg.of_grid)
    base = {k: getattr(cfg, k) for k in keys}
    variants = [dict(zip(keys, combo)) for combo in itertools.product(*cfg.of_grid.values())]
    variants = [v for v in variants if not _same(v, base)]
    return [base] + variants


def _same(a: dict, b: dict) -> bool:
    return all(math.isclose(float(a[k]), float(b[k]), abs_tol=1e-12) for k in b)


def run_grid(h: History, cfg: Config, variants: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly returns of every variant (columns 0..n-1, 0 is live) and their average name count.

    Same picks as strategy_weights(), computed faster: each rule is evaluated
    once per distinct value of the fields it reads, then combined per variant.
    """
    bt = backtest_cfg(cfg)
    cfgs = [dataclasses.replace(bt, **v) for v in variants]
    counts = np.zeros((len(h.rebalances), len(variants)))
    called: list[int] = []

    def weights_at(k: int) -> pd.DataFrame:
        called.append(k)
        order = ranked(h.screens[h.rebalances[k]], bt)
        cache: dict[tuple, np.ndarray] = {}
        w = np.zeros((len(variants), len(order)))
        for i, c in enumerate(cfgs):
            ok = np.ones(len(order), dtype=bool)
            for rule, fields in RULE_FIELDS.items():
                key = (rule,) + tuple(getattr(c, f) for f in fields)
                if key not in cache:
                    cache[key] = rule_result(rule, order, c).to_numpy(
                        dtype=bool, na_value=rule in c.optional_rules)
                ok &= cache[key]
            top = np.flatnonzero(ok)[: c.target_names]
            if len(top):
                w[i, top] = min(1.0 / len(top), c.max_weight)
            counts[k, i] = len(top)
        return pd.DataFrame(w, index=range(len(variants)), columns=order["code"].to_numpy())

    rets, _ = simulate(h.prices, h.rebalances, weights_at, cfg.bt_cost_bp)
    return rets, pd.DataFrame({"avg_names": counts[called].mean(axis=0)})


def grid_table(rets: pd.DataFrame, variants: list[dict], names: pd.DataFrame, cfg: Config,
               bench: pd.Series, universe: pd.Series) -> pd.DataFrame:
    rows = []
    bcagr = perf(bench, cfg.bt_rf).get("cagr", np.nan)
    ucagr = perf(universe, cfg.bt_rf).get("cagr", np.nan)
    for i, v in enumerate(variants):
        p = perf(rets[i], cfg.bt_rf)
        rows.append({"variant": i, **v, "cagr": p.get("cagr"), "sharpe": p.get("sharpe"),
                     "max_dd": p.get("max_dd"), "vs_benchmark": p.get("cagr", np.nan) - bcagr,
                     "vs_universe": p.get("cagr", np.nan) - ucagr,
                     "avg_names": names["avg_names"].iloc[i]})
    return pd.DataFrame(rows)


def sensitivity(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Move one threshold at a time from the live setting, keep the rest."""
    keys = list(cfg.of_grid)
    base = {k: getattr(cfg, k) for k in keys}
    rows = []
    for k, values in cfg.of_grid.items():
        for val in values:
            want = dict(base, **{k: val})
            hit = table[np.logical_and.reduce([np.isclose(table[a].astype(float), float(b))
                                               for a, b in want.items()])]
            if hit.empty:
                continue
            r = hit.iloc[0]
            rows.append({"threshold": k, "value": val, "live": math.isclose(float(val), float(base[k])),
                         "cagr": r["cagr"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
                         "vs_benchmark": r["vs_benchmark"], "avg_names": r["avg_names"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- PBO

def distinct_columns(x: np.ndarray) -> np.ndarray:
    """Variants that held the same names have the same returns: keep one of each."""
    _, keep = np.unique(np.round(x, 12), axis=1, return_index=True)
    return x[:, np.sort(keep)]


def pbo(x: np.ndarray, n_blocks: int) -> dict:
    """x: months x variants of returns. Combinatorially symmetric cross-validation."""
    x = distinct_columns(x)
    t, s = x.shape
    n_blocks -= n_blocks % 2
    size = t // max(n_blocks, 1)
    out = {"variants": s, "blocks": n_blocks, "block_months": size}
    if s < 2 or n_blocks < 2 or size < 2:
        out["note"] = ("every variant held the same names" if s < 2
                       else "too few months for the blocks")
        return out
    x = x[t - size * n_blocks:]                  # drop the oldest leftover months
    block = np.repeat(np.arange(n_blocks), size)
    logits, is_best, oos_best = [], [], []
    for combo in itertools.combinations(range(n_blocks), n_blocks // 2):
        ins = np.isin(block, combo)
        sr_in = sharpe_ratios(x[ins], annual=False)
        sr_out = sharpe_ratios(x[~ins], annual=False)
        best = int(np.argmax(sr_in))
        rank = pd.Series(sr_out).rank(method="average").iloc[best]
        w = rank / (s + 1)
        logits.append(math.log(w / (1 - w)))
        is_best.append(sr_in[best])
        oos_best.append(sr_out[best])
    logits, is_best, oos_best = map(np.array, (logits, is_best, oos_best))
    slope = np.polyfit(is_best, oos_best, 1)[0] if np.ptp(is_best) > 0 else float("nan")
    out.update(combos=len(logits), pbo=float((logits <= 0).mean()),
               logit_median=float(np.median(logits)), p_oos_loss=float((oos_best < 0).mean()),
               degradation_slope=float(slope),
               is_sharpe_median=float(np.median(is_best)) * math.sqrt(12),
               oos_sharpe_median=float(np.median(oos_best)) * math.sqrt(12))
    return out


# ---------------------------------------------------------------- deflated Sharpe

def expected_max_sharpe(sr_var: float, n: float) -> float:
    """Expected best Sharpe of n tries whose true Sharpe is zero (per period)."""
    if n <= 1 or sr_var <= 0:
        return 0.0
    return math.sqrt(sr_var) * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n)
                                + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n * math.e)))


def probabilistic_sharpe(sr: float, sr0: float, t: int, skew: float, kurt: float) -> float:
    """P(true Sharpe > sr0) given an observed per-period Sharpe over t periods."""
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    return _N.cdf((sr - sr0) * math.sqrt(t - 1) / math.sqrt(max(denom, 1e-12)))


def effective_trials(x: np.ndarray) -> tuple[float, float]:
    """(average correlation, effective number of independent variants)."""
    x = distinct_columns(x)
    x = x[:, x.std(axis=0) > 1e-12]
    n = x.shape[1]
    if n < 2:
        return float("nan"), float(n)
    c = np.corrcoef(x.T)
    rho = float(np.nanmean(c[~np.eye(n, dtype=bool)]))
    rho = min(max(rho, 0.0), 1.0)
    return rho, rho + (1 - rho) * n


def deflated_sharpe(x: np.ndarray, live: int = 0) -> dict:
    """DSR of the live variant (column `live`) and of the grid's best, with the grid as the tries."""
    t = x.shape[0]
    sr_all = sharpe_ratios(x, annual=False)
    uniq = sharpe_ratios(distinct_columns(x), annual=False)
    sr_var = float(np.var(uniq, ddof=1)) if len(uniq) > 1 else 0.0
    rho, n_eff = effective_trials(x)
    out = {"months": t, "variants": len(uniq), "avg_corr": rho, "effective_variants": n_eff,
           "sharpe_sd_across_variants": math.sqrt(sr_var) * math.sqrt(12)}
    for label, col in (("live", live), ("best", int(np.argmax(sr_all)))):
        r = pd.Series(x[:, col])
        sr, skew, kurt = sr_all[col], float(r.skew()), float(r.kurt() + 3)
        out[f"{label}_variant"] = col
        out[f"{label}_sharpe"] = sr * math.sqrt(12)
        out[f"{label}_psr"] = probabilistic_sharpe(sr, 0.0, t, skew, kurt)
        for tag, n in (("eff", n_eff), ("all", len(uniq))):
            sr0 = expected_max_sharpe(sr_var, n)
            out[f"sr0_{tag}"] = sr0 * math.sqrt(12)
            out[f"{label}_dsr_{tag}"] = probabilistic_sharpe(sr, sr0, t, skew, kurt)
    return out
