"""Backtest of the numbers layer, and the history it runs on.

Phase 2 can't be backtested: a model reading a 2018 有報 already knows how the
company did afterwards. Phase 3 needs years of 有報 numbers per company. What
can be tested honestly is the Phase 1 screen, so that is what this does:

- every June (bt_rebalance_month), run the Phase 1 screen on what was public
  before the month's last trading day: the company list on that day, 決算短信
  disclosed before it, and the 60 trading days of prices before it
- buy the top target_names passes by score at that day's close, equal weight,
  at most max_weight each, the rest in cash
- hold for a year, marked at every month-end, then sell or resize
- a name with no price at a later month-end has been delisted: its value is
  frozen at the last month-end price and held as cash from then on

simulate() runs any number of portfolios at once (one row of weights each).
The strategy, the equal-weight universe, the random portfolios and the
threshold grid all go through it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .config import Config
from .fundamentals import parse_bars, parse_fins, parse_master, parse_prices
from .jquants import cached_bars_window, cached_fins, cached_master, month_end_bars
from .screen import apply_rules, pass_mask, screen_metrics
from .universe import base_universe

SQRT12 = math.sqrt(12)


@dataclass
class History:
    """Everything the backtest needs, already point in time."""
    rebalances: list[pd.Timestamp]
    screens: dict[pd.Timestamp, pd.DataFrame]   # apply_rules() output, live thresholds
    funnels: dict[pd.Timestamp, dict]
    prices: pd.DataFrame          # month-end closes: index = month-ends, columns = codes
    names: dict[str, str]
    benchmark: str
    notes: list[str] = field(default_factory=list)


def backtest_cfg(cfg: Config) -> Config:
    """The live config with the backtest's market codes and optional rules."""
    return dataclasses.replace(cfg, market_codes=cfg.bt_market_codes,
                               optional_rules=cfg.bt_optional_rules)


# ---------------------------------------------------------------- history

def build_history(prices: pd.DataFrame, master_at: Callable, bars_before: Callable,
                  fins: pd.DataFrame, cfg: Config, progress: bool = False) -> History:
    """prices: month-end closes, wide. master_at(day): parsed company list on that day.
    bars_before(day): parsed daily bars strictly before that day, for liquidity."""
    bt = backtest_cfg(cfg)
    prices = prices.sort_index()
    rebalances = [d for d in prices.index if d.month == cfg.bt_rebalance_month]
    if not rebalances:
        raise RuntimeError(f"no month-end price for month {cfg.bt_rebalance_month} in the window")
    screens, funnels, names, notes = {}, {}, {}, []
    for day in rebalances:
        master = master_at(day)
        names.update(zip(master["code"], master["name"]))
        df, funnel = screen_metrics(master, fins, bars_before(day), day.date().isoformat(), bt)
        screens[day] = apply_rules(df, bt, funnel)
        funnels[day] = funnel
        enough = funnel.get("enough_history", 0)
        if progress:
            print(f"  {day:%Y-%m-%d}: {funnel.get('liquid')} liquid, {enough} with enough history, "
                  f"{funnel.get('pass')} pass")
        if isinstance(funnel.get("liquid"), str):
            notes.append(f"{day:%Y-%m-%d}: no prices before the rebalance, so the liquidity "
                         "filter was skipped.")
        if enough < cfg.bt_min_enough:
            notes.append(f"{day:%Y-%m-%d}: only {enough} companies had {cfg.min_years}+ years of "
                         "results. If your J-Quants plan has less history, start later.")
    return History(rebalances, screens, funnels, prices, names, cfg.market_proxy, notes)


def load_history(cfg: Config, start_year: int, end: str, client=None,
                 progress: bool = False) -> History:
    """Build the history from the J-Quants cache, downloading what's missing if a client is given."""
    end_d = dt.date.fromisoformat(end)
    months = pd.period_range(f"{start_year}-{cfg.bt_rebalance_month:02d}", end[:7], freq="M")
    if len(months) == 0:
        raise RuntimeError(f"start {start_year} is after end {end}")
    if progress:
        print(f"month-end prices, {len(months)} months (cached) ...")
    frames, missing, adjusted = [], [], True
    for p in months:
        day, recs = month_end_bars(cfg, p.year, p.month, end_d, client)
        if day is None:
            missing.append(str(p))
            continue
        adjusted &= "AdjC" in recs[0]
        frames.append(parse_prices(recs))
    if not frames:
        raise FileNotFoundError("no month-end prices cached. Set JQUANTS_API_KEY and run backtest "
                                "again: it downloads what it needs.")
    long = pd.concat(frames).dropna(subset=["close"]).drop_duplicates(["date", "code"])
    prices = long.pivot(index="date", columns="code", values="close").sort_index()

    bt = backtest_cfg(cfg)
    masters: dict[pd.Timestamp, pd.DataFrame] = {}

    def master_at(day: pd.Timestamp) -> pd.DataFrame:
        if day not in masters:
            try:
                masters[day] = parse_master(cached_master(cfg, day.date().isoformat(), client))
            except FileNotFoundError as e:
                raise FileNotFoundError(f"{e} Or set JQUANTS_API_KEY: backtest downloads what "
                                        "it needs.") from None
        return masters[day]

    rebalances = [d for d in prices.index if d.month == cfg.bt_rebalance_month]
    codes: set[str] = set()
    for day in rebalances:
        codes |= set(base_universe(master_at(day), bt)["code"])
    if progress:
        print(f"fins/summary for {len(codes)} companies that were in the universe at some point ...")
    fins = parse_fins(cached_fins(cfg, sorted(codes), client, progress=progress))

    def bars_before(day: pd.Timestamp) -> pd.DataFrame:
        prev = (day - pd.Timedelta(days=1)).date().isoformat()
        return parse_bars(cached_bars_window(cfg, prev, cfg.liquidity_days, client))

    if progress:
        print(f"screening {len(rebalances)} rebalance dates ...")
    h = build_history(prices, master_at, bars_before, fins, cfg, progress=progress)
    if missing:
        h.notes.append(f"no prices found for {len(missing)} month-ends ({', '.join(missing[:6])}): "
                       "those months are skipped and the next month carries their move.")
    if not adjusted:
        h.notes.append("The bars have no AdjC, so returns use the raw close and a stock split "
                       "shows up as a loss. Check the big moves below.")
    return h


# ---------------------------------------------------------------- weights

def ranked(screen: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Companies the screen could rank (enough history), best score first."""
    s = screen[screen["n_years"] >= cfg.min_years]
    return s.sort_values(["quality_score", "code"], ascending=[False, True])


def strategy_weights(screen: pd.DataFrame, cfg: Config, mask: pd.Series | None = None,
                     order: pd.DataFrame | None = None) -> pd.Series:
    """Top target_names passes by score, equal weight, at most max_weight each.
    cfg must already be a backtest_cfg(). mask and order can be passed in to save time."""
    order = ranked(screen, cfg) if order is None else order
    mask = pass_mask(screen, cfg) if mask is None else mask
    top = order[mask.reindex(order.index, fill_value=False)].head(cfg.target_names)
    if top.empty:
        return pd.Series(dtype=float)
    return pd.Series(min(1.0 / len(top), cfg.max_weight), index=top["code"].to_numpy())


def universe_weights(screen: pd.DataFrame, cfg: Config) -> pd.Series:
    """Equal weight in every company the screen ranked: what the rules are measured against."""
    codes = ranked(screen, cfg)["code"].to_numpy()
    return pd.Series(1.0 / len(codes), index=codes) if len(codes) else pd.Series(dtype=float)


# ---------------------------------------------------------------- engine

def simulate(prices: pd.DataFrame, rebalances: list[pd.Timestamp], weights,
             cost_bp: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly returns of many portfolios at once.

    weights: a list, or a function of the rebalance number, giving a DataFrame
    per rebalance: one row per portfolio (same index every time), one column per
    code, target weights. Weights may sum to less than 1; the rest is cash.

    Buys at the rebalance close. A name with no price that day can't be bought
    and its weight stays in cash. Weights drift until the next rebalance. Every
    yen traded costs cost_bp. Returns (monthly returns: month-ends x portfolios,
    turnover: rebalances x portfolios, as a share of the portfolio's value).
    """
    get = weights.__getitem__ if isinstance(weights, list) else weights
    marks = prices.index
    c = cost_bp / 1e4
    out, turn = [], {}
    prev: pd.DataFrame | None = None
    ids = None
    for k, start in enumerate(rebalances):
        end = rebalances[k + 1] if k + 1 < len(rebalances) else marks[-1]
        if end <= start:
            continue
        seg = prices.loc[start:end]
        W = get(k).fillna(0.0)
        if ids is None:
            ids = W.index
        W = W.reindex(ids).fillna(0.0)
        W = W.loc[:, (W != 0).any(axis=0)]
        p0 = seg.iloc[0].reindex(W.columns)
        W = W.loc[:, (p0.notna() & (p0 > 0)).to_numpy()]
        codes = W.columns
        rel = (seg[codes].ffill() / seg[codes].iloc[0]).to_numpy()   # month-ends x codes
        w = W.to_numpy()
        value = w @ rel.T + (1.0 - w.sum(axis=1))[:, None]           # portfolios x month-ends
        traded = (W.sub(prev, fill_value=0.0) if prev is not None else W).abs().sum(axis=1)
        traded = traded.reindex(ids).fillna(0.0)
        turn[start] = traded
        after_cost = value * (1.0 - c * traded.to_numpy())[:, None]
        before = np.concatenate([np.ones((len(ids), 1)), after_cost[:, 1:-1]], axis=1)
        out.append(pd.DataFrame((after_cost[:, 1:] / before - 1.0).T, index=seg.index[1:], columns=ids))
        # weights at the end as a share of value; a name with no price at the end is cash now
        alive = seg[codes].iloc[-1].notna().to_numpy()
        prev = pd.DataFrame(w * rel[-1] * alive / value[:, -1:], index=ids, columns=codes)
    if not out:
        raise RuntimeError("the backtest window holds no full month after the first rebalance")
    return pd.concat(out), pd.DataFrame(turn).T


# ---------------------------------------------------------------- statistics

def perf(r: pd.Series, rf: float = 0.0, bench: pd.Series | None = None) -> dict:
    """Return, risk and drawdown of monthly returns. rf: yearly cash rate."""
    r = r.dropna().astype(float)
    n = len(r)
    if n < 2:
        return {"months": n}
    curve = (1 + r).cumprod()
    peak = np.maximum(curve.cummax(), 1.0)
    dd = curve / peak - 1
    under = (dd < 0).astype(int)
    runs = under.groupby((under == 0).cumsum()).sum()
    rf_m = (1 + rf) ** (1 / 12) - 1
    ex = r - rf_m
    sd = r.std(ddof=1)
    down = math.sqrt((ex.clip(upper=0) ** 2).mean())
    out = {
        "months": n, "total": curve.iloc[-1] - 1, "cagr": curve.iloc[-1] ** (12 / n) - 1,
        "vol": sd * SQRT12, "sharpe": ex.mean() / sd * SQRT12 if sd > 0 else float("nan"),
        "sortino": ex.mean() / down * SQRT12 if down > 0 else float("nan"),
        "max_dd": dd.min(), "max_dd_trough": dd.idxmin().date().isoformat() if dd.min() < 0 else "",
        "longest_underwater_months": int(runs.max()) if len(runs) else 0,
        "worst_month": r.min(), "best_month": r.max(), "positive_months": (r > 0).mean(),
        "skew": r.skew(), "kurtosis": r.kurt() + 3,
    }
    if bench is not None:
        b = bench.reindex(r.index).astype(float)
        both = pd.concat([r, b], axis=1).dropna()
        if len(both) >= 2:
            a = both.iloc[:, 0] - both.iloc[:, 1]
            te = a.std(ddof=1) * SQRT12
            bc = (1 + both.iloc[:, 1]).prod() ** (12 / len(both)) - 1
            sc = (1 + both.iloc[:, 0]).prod() ** (12 / len(both)) - 1
            var = both.iloc[:, 1].var(ddof=1)
            out.update(excess_cagr=sc - bc, tracking_error=te,
                       info_ratio=a.mean() * 12 / te if te > 0 else float("nan"),
                       beta=both.cov().iloc[0, 1] / var if var > 0 else float("nan"),
                       corr=both.corr().iloc[0, 1])
    return out


# ---------------------------------------------------------------- the strategy

@dataclass
class Backtest:
    history: History
    weights: list[pd.Series]
    returns: pd.DataFrame          # monthly: strategy, universe, benchmark
    turnover: pd.Series            # strategy, per rebalance
    holdings: pd.DataFrame
    years: pd.DataFrame
    stats: pd.DataFrame            # one row per series


def holdings_table(h: History, weights: list[pd.Series]) -> pd.DataFrame:
    rows = []
    for k, (day, w) in enumerate(zip(h.rebalances, weights)):
        end = h.rebalances[k + 1] if k + 1 < len(h.rebalances) else h.prices.index[-1]
        if end <= day:
            continue
        seg = h.prices.loc[day:end]
        scores = h.screens[day].set_index("code")["quality_score"]
        for code, wt in w.items():
            px = seg[code] if code in seg.columns else pd.Series(np.nan, index=seg.index)
            bought = pd.notna(px.iloc[0])
            monthly = px.ffill().pct_change(fill_method=None).iloc[1:]
            rows.append({
                "rebalance": day.date().isoformat(), "code": code, "name": h.names.get(code, ""),
                "weight": wt if bought else 0.0, "score": scores.get(code),
                "period_return": px.ffill().iloc[-1] / px.iloc[0] - 1 if bought else np.nan,
                "delisted": bool(bought and pd.isna(px.iloc[-1])),
                "not_bought": not bought,
                # a split shows as a fall, a share consolidation (株式併合) as a jump
                "big_move": bool(((monthly <= -0.4) | (monthly >= 1.0)).any()),
            })
    return pd.DataFrame(rows, columns=["rebalance", "code", "name", "weight", "score", "period_return",
                                       "delisted", "not_bought", "big_move"])


def run_backtest(h: History, cfg: Config) -> Backtest:
    bt = backtest_cfg(cfg)
    strat = [strategy_weights(h.screens[d], bt) for d in h.rebalances]
    univ = [universe_weights(h.screens[d], bt) for d in h.rebalances]
    frames = [pd.DataFrame([s, u], index=["strategy", "universe"]) for s, u in zip(strat, univ)]
    rets, turnover = simulate(h.prices, h.rebalances, frames, cfg.bt_cost_bp)
    if h.benchmark in h.prices.columns:
        b = h.prices[h.benchmark].loc[h.rebalances[0]:].ffill().pct_change(fill_method=None).iloc[1:]
        rets["benchmark"] = b.reindex(rets.index)
    else:
        rets["benchmark"] = np.nan
        h.notes.append(f"no prices for the benchmark {h.benchmark}: comparisons with it are blank.")

    years = []
    for k, day in enumerate(h.rebalances):
        end = h.rebalances[k + 1] if k + 1 < len(h.rebalances) else h.prices.index[-1]
        if end <= day:
            continue
        seg = rets.loc[(rets.index > day) & (rets.index <= end)]
        f = h.funnels[day]
        years.append({"from": day.date().isoformat(), "to": end.date().isoformat(), "months": len(seg),
                      **{c: (1 + seg[c]).prod() - 1 if seg[c].notna().all() else np.nan
                         for c in ["strategy", "universe", "benchmark"]},
                      "names": len(strat[k]), "passes": f.get("pass"),
                      "enough_history": f.get("enough_history"), "liquid": f.get("liquid"),
                      "turnover": turnover.loc[day, "strategy"]})
    stats = pd.DataFrame({c: perf(rets[c], cfg.bt_rf, None if c == "benchmark" else rets["benchmark"])
                          for c in ["strategy", "universe", "benchmark"]}).T
    return Backtest(h, strat, rets, turnover["strategy"], holdings_table(h, strat),
                    pd.DataFrame(years), stats)
