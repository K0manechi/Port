"""Runs the four checks on a History and writes them up in one report:
backtest, Monte Carlo, overfitting and Kelly."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import Backtest, History, run_backtest
from .config import Config
from .kelly import kelly
from .montecarlo import bootstrap, random_portfolios
from .overfit import deflated_sharpe, grid_table, grid_variants, pbo, run_grid, sensitivity

SERIES = {"strategy": "strategy", "universe": "equal-weight universe", "benchmark": "TOPIX (1306 ETF)"}


def analyse(h: History, cfg: Config, grid: bool = True, progress: bool = False) -> tuple:
    """(backtest, Monte Carlo, random portfolios, grid or None, Kelly)."""
    rng = np.random.default_rng(cfg.mc_seed)
    b = run_backtest(h, cfg)
    series = b.returns[["strategy", "universe", "benchmark"]].dropna(axis=1, how="all")
    if progress:
        print(f"Monte Carlo: {cfg.mc_paths:,} bootstrap paths, {cfg.mc_random_portfolios:,} random portfolios ...")
    mc = bootstrap(series, cfg, rng)
    rnd = random_portfolios(b, cfg, rng)
    g = None
    if grid:
        variants = grid_variants(cfg)
        if progress:
            print(f"overfitting: {len(variants)} threshold variants ...")
        rets, names = run_grid(h, cfg, variants)
        table = grid_table(rets, variants, names, cfg, b.returns["benchmark"], b.returns["universe"])
        x = rets.to_numpy()
        g = {"table": table, "sensitivity": sensitivity(table, cfg), "pbo": pbo(x, cfg.of_blocks),
             "dsr": deflated_sharpe(x, live=0), "returns": rets}
    kel = kelly(b.returns["strategy"], mc["strategy_paths"], cfg, rng)
    return b, mc, rnd, g, kel


def _na(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or (x is pd.NA)


def _p(x, d=1) -> str:
    return "" if _na(x) else f"{x * 100:.{d}f}%"


def _n(x, d=2) -> str:
    return "" if _na(x) else f"{x:.{d}f}"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if _na(v) else str(v).replace("|", "/") for v in r) + " |")
    return "\n".join(lines) + "\n"


def _stats_view(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, label in SERIES.items():
        s = stats.loc[key]
        rows.append({"": label, "CAGR": _p(s.get("cagr")), "total": _p(s.get("total"), 0),
                     "volatility": _p(s.get("vol")), "Sharpe": _n(s.get("sharpe")),
                     "Sortino": _n(s.get("sortino")), "max drawdown": _p(s.get("max_dd")),
                     "longest under water": "" if _na(s.get("longest_underwater_months"))
                     else f"{int(s['longest_underwater_months'])} months",
                     "worst month": _p(s.get("worst_month")),
                     "vs TOPIX": _p(s.get("excess_cagr")), "beta": _n(s.get("beta")),
                     "info ratio": _n(s.get("info_ratio"))})
    return pd.DataFrame(rows)


def _reading_backtest(strategy: float, topix: float, universe: float) -> str:
    beat = [name for name, x in (("TOPIX", topix), ("the universe", universe)) if not _na(x) and strategy > x]
    if len(beat) == 2:
        return "ahead of both"
    return f"ahead of {beat[0]} only" if beat else "behind both"


def _reading_random(p: float) -> str:
    return ("unlikely to be luck within this universe" if p < 0.05
            else "can't be told apart from luck within this universe")


def _reading_pbo(x: float) -> str:
    if _na(x):
        return ""
    if x < 0.2:
        return "low: the best variant in one half of the years usually stays above the median in the other"
    if x < 0.5:
        return "moderate: the in-sample winner often slips out of sample"
    return "high: picking the best backtest does no better than picking a variant at random"


def _reading_dsr(x: float) -> str:
    if _na(x):
        return ""
    return ("clears 95%: the Sharpe survives the number of variants tried" if x >= 0.95
            else "below 95%: the Sharpe could come from trying many variants")


def write_backtest(b: Backtest, mc: dict, rnd: dict, grid: dict | None, kel: dict, cfg: Config,
                   tag: str = "", synthetic: bool = False) -> dict[str, Path]:
    h = b.history
    first, last = h.rebalances[0].date().isoformat(), b.returns.index[-1].date().isoformat()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}{first}_{last}"
    paths = {"monthly": out / f"backtest_monthly_{stem}.csv",
             "holdings": out / f"backtest_holdings_{stem}.csv",
             "report": out / f"backtest_report_{stem}.md"}

    monthly = b.returns.copy()
    for c in ["strategy", "universe", "benchmark"]:
        monthly[f"{c}_value"] = (1 + monthly[c]).cumprod()
    monthly.index.name = "month_end"
    monthly.to_csv(paths["monthly"], encoding="utf-8-sig")
    b.holdings.to_csv(paths["holdings"], index=False, encoding="utf-8-sig")
    if grid is not None:
        paths["grid"] = out / f"backtest_grid_{stem}.csv"
        grid["table"].to_csv(paths["grid"], index=False, encoding="utf-8-sig")

    s, u, m = (b.stats.loc[k] for k in ("strategy", "universe", "benchmark"))
    md = [f"# Backtest, Monte Carlo, overfitting and Kelly: {first} to {last}\n\n"]
    if synthetic:
        md.append("**Synthetic data.** The demo market below was built to show the machinery. "
                  "Its numbers say nothing about real stocks.\n\n")
    md.append(f"This tests the Phase 1 numbers screen only. Every {_month(cfg.bt_rebalance_month)} it "
              "runs the screen on what was public before the month's last trading day, buys the top "
              f"{cfg.target_names} passes by score at that day's close, and holds them for a year. "
              "Phase 2 (the LLM read) and Phase 3 (the price check) aren't in it: Phase 2 would "
              "read old filings knowing the future, and Phase 3 needs years of 有報 numbers per "
              "company. Returns are price only, for the strategy and TOPIX alike.\n\n")

    # ---------------------------------------------------------------- summary
    summary = [
        {"check": "Backtest", "result": f"CAGR {_p(s['cagr'])} vs TOPIX {_p(m.get('cagr'))} and the "
                                         f"equal-weight universe {_p(u['cagr'])}, over {int(s['months'])} months",
         "reading": _reading_backtest(s["cagr"], m.get("cagr"), u["cagr"])},
        {"check": "Worst drawdown", "result": f"{_p(s['max_dd'])}, at most {int(s['longest_underwater_months'])} "
                                              "months below a previous high",
         "reading": f"TOPIX: {_p(m.get('max_dd'))}"},
        {"check": "Random portfolios", "result": f"beat {rnd['beaten']:.0%} of {rnd['n']:,} random picks "
                                                 f"from the same universe (p = {rnd['p_value']:.3f})",
         "reading": _reading_random(rnd["p_value"])},
    ]
    t = mc["table"].set_index("series")
    behind = mc["behind"].set_index("years")
    hz = cfg.mc_horizon_years
    if "strategy" in t.index:
        r = t.loc["strategy"]
        pb = behind.loc[hz, "p_behind_benchmark"] if hz in behind.index and "p_behind_benchmark" in behind else np.nan
        summary.append({"check": f"Monte Carlo, {hz} years",
                        "result": f"median CAGR {_p(r['cagr_p50'])}, 5th percentile {_p(r['cagr_p5'])}, "
                                  f"median worst drawdown {_p(r['max_dd_median'])}",
                        "reading": f"trails TOPIX over {hz} years in {_p(pb, 0)} of paths"})
    if grid is not None:
        pb_, ds = grid["pbo"], grid["dsr"]
        summary.append({"check": "Overfitting (PBO)",
                        "result": f"{_n(pb_.get('pbo'))} over {pb_.get('combos', 0)} splits of "
                                  f"{pb_.get('variants')} distinct variants" if "pbo" in pb_ else pb_.get("note", ""),
                        "reading": _reading_pbo(pb_.get("pbo", np.nan))})
        summary.append({"check": "Deflated Sharpe",
                        "result": f"{_n(ds['live_dsr_eff'])} for the live thresholds "
                                  f"(Sharpe {_n(ds['live_sharpe'])}, {ds['effective_variants']:.1f} effective variants)",
                        "reading": _reading_dsr(ds["live_dsr_eff"])})
    summary.append({"check": "Kelly", "result": f"{_p(kel['recommended'], 0)} of capital in the strategy, "
                                                 f"{_p(kel['per_name'])} per name",
                    "reading": f"full Kelly says {kel['point']:.2f}x; see section 4 for why less"})
    md += ["## Summary\n\n", _md(pd.DataFrame(summary))]

    # ---------------------------------------------------------------- 1. backtest
    md += ["\n## 1. Backtest\n\n",
           f"Equal-weight universe: every company the screen ranked that year (liquid, "
           f"{cfg.min_years}+ years of results), equal weight, same costs. If the strategy doesn't "
           "beat it, the rules add nothing over the universe they start from.\n\n",
           _md(_stats_view(b.stats)),
           f"\nCosts: {cfg.bt_cost_bp:g} bp on every yen traded. Cash earns {_p(cfg.bt_rf)} a year. "
           f"Average turnover per rebalance: {_p(b.turnover.iloc[1:].mean(), 0) if len(b.turnover) > 1 else 'n/a'} "
           "(buys plus sells, the first purchase left out).\n\n",
           "### Year by year\n\n"]
    y = b.years
    md.append(_md(pd.DataFrame({
        "from": y["from"], "to": y["to"], "strategy": y["strategy"].map(_p),
        "universe": y["universe"].map(_p), "TOPIX": y["benchmark"].map(_p),
        "names held": y["names"], "passes": y["passes"], "enough history": y["enough_history"],
        "liquid": y["liquid"], "turnover": y["turnover"].map(lambda x: _p(x, 0))})))
    beat = (y["strategy"] > y["benchmark"]).sum()
    md.append(f"\nAhead of TOPIX in {beat} of {len(y)} holding years.\n\n")

    md.append("### Holdings\n\n")
    hold = b.holdings
    for day, g in hold.groupby("rebalance", sort=True):
        parts = [f"{c[:4]} {n} ({_p(r, 0)})" for c, n, r in zip(g["code"], g["name"], g["period_return"])]
        md.append(f"- **{day}**: " + (", ".join(parts) if parts else "nothing passed; all cash") + "\n")

    md.append("\n### Data checks\n\n")
    checks = []
    for _, r in hold[hold["delisted"]].iterrows():
        checks.append(f"- {r['rebalance']} {r['code'][:4]} {r['name']}: no price at the period's end. "
                      f"Treated as delisted and sold at the last month-end close ({_p(r['period_return'], 0)}). "
                      "Check what happened: a buyout usually paid a little more, a failure less.")
    for _, r in hold[hold["not_bought"]].iterrows():
        checks.append(f"- {r['rebalance']} {r['code'][:4]} {r['name']}: no price on the rebalance day, "
                      "so it wasn't bought; its weight stayed in cash.")
    for _, r in hold[hold["big_move"]].iterrows():
        checks.append(f"- {r['rebalance']} {r['code'][:4]} {r['name']}: fell 40% or more, or doubled, in "
                      "one month. If that was a split or a share consolidation, the prices aren't adjusted.")
    checks += [f"- {n}" for n in h.notes]
    md.append("\n".join(checks) + "\n" if checks else "Nothing to flag.\n")

    # ---------------------------------------------------------------- 2. Monte Carlo
    md += ["\n## 2. Monte Carlo\n\n",
           f"### Bootstrap: {hz} years drawn from these {mc['months']} months\n\n",
           f"{cfg.mc_paths:,} paths built from {cfg.mc_block_months}-month blocks of the backtest, drawn "
           "at random with replacement. The strategy, the universe and TOPIX are drawn together. "
           "This is the backtest's own months in another order. It can't show a crisis worse than "
           "the worst block in the sample.\n\n"]
    tv = t.reset_index()
    md.append(_md(pd.DataFrame({
        "": tv["series"].map(SERIES), "CAGR p5": tv["cagr_p5"].map(_p), "p25": tv["cagr_p25"].map(_p),
        "median": tv["cagr_p50"].map(_p), "p75": tv["cagr_p75"].map(_p), "p95": tv["cagr_p95"].map(_p),
        "median worst drawdown": tv["max_dd_median"].map(_p), "1-in-20 worst drawdown": tv["max_dd_p5"].map(_p),
        "P(drawdown ≥ 30%)": tv["p_dd_30"].map(lambda x: _p(x, 0)),
        "P(lose money)": tv["p_loss"].map(lambda x: _p(x, 0)),
        f"{cfg.capital / 1e6:,.0f}m yen becomes (median)": tv["end_value_median"].map(lambda x: f"{x / 1e6:,.1f}m"),
        "(1 in 20)": tv["end_value_p5"].map(lambda x: f"{x / 1e6:,.1f}m")})))
    md.append("\n### How often the strategy trails\n\n")
    bv = mc["behind"]
    md.append(_md(pd.DataFrame({"over": bv["years"].map(lambda x: f"{x} year" + ("s" if x != 1 else "")),
                                "behind TOPIX": bv.get("p_behind_benchmark", pd.Series(dtype=float)).map(lambda x: _p(x, 0)),
                                "behind the universe": bv.get("p_behind_universe", pd.Series(dtype=float)).map(lambda x: _p(x, 0))})))
    md.append("\nA strategy that trails for three years in a row gets abandoned. Know these odds before "
              "you start.\n\n")
    md += ["### Random portfolios\n\n",
           f"{rnd['n']:,} portfolios with the strategy's name count and weights at every rebalance, "
           "names drawn at random from the companies the screen ranked that year. Same costs and "
           "holding rules.\n\n",
           _md(pd.DataFrame([{"": "random portfolios", "CAGR p5": _p(rnd["cagr_p5"]), "median": _p(rnd["cagr_p50"]),
                              "p95": _p(rnd["cagr_p95"]), "strategy": _p(rnd["strategy_cagr"]),
                              "strategy beat": f"{rnd['beaten']:.0%}", "p-value (CAGR)": f"{rnd['p_value']:.3f}",
                              "p-value (Sharpe)": f"{rnd['p_value_sharpe']:.3f}"}])),
           "\nThe p-value is the share of random portfolios that did at least as well. Below 0.05: "
           "the picks are unlikely to be luck. It says nothing about luck in the universe itself.\n"]

    # ---------------------------------------------------------------- 3. overfitting
    md.append("\n## 3. Overfitting\n\n")
    if grid is None:
        md.append("_skipped (--no-grid)_\n")
    else:
        gt, sens, pb_, ds = grid["table"], grid["sensitivity"], grid["pbo"], grid["dsr"]
        md += [f"Every combination of {', '.join(cfg.of_grid)} ({len(gt)} variants) was backtested on "
               "the same history. Variant 0 is the live setting.\n\n",
               "### One threshold at a time\n\n",
               "The others stay at the live setting. A screen that only works at one exact value is "
               "fitted to the past.\n\n"]
        md.append(_md(pd.DataFrame({
            "threshold": sens["threshold"], "value": sens["value"].map(lambda v: f"{v:g}"),
            "": sens["live"].map(lambda x: "live" if x else ""), "CAGR": sens["cagr"].map(_p),
            "Sharpe": sens["sharpe"].map(_n), "max drawdown": sens["max_dd"].map(_p),
            "vs TOPIX": sens["vs_benchmark"].map(_p), "avg names": sens["avg_names"].map(lambda x: _n(x, 1))})))
        live = gt.iloc[0]
        rank = int((gt["sharpe"] > live["sharpe"]).sum()) + 1
        best = gt.loc[gt["sharpe"].idxmax()]
        params = ", ".join(f"{k} {best[k]:g}" for k in cfg.of_grid)
        md += ["\n### The whole grid\n\n",
               _md(pd.DataFrame([{
                   "variants": len(gt), "beat TOPIX": f"{(gt['vs_benchmark'] > 0).mean():.0%}",
                   "beat the universe": f"{(gt['vs_universe'] > 0).mean():.0%}",
                   "CAGR p10": _p(gt["cagr"].quantile(0.1)), "median": _p(gt["cagr"].median()),
                   "p90": _p(gt["cagr"].quantile(0.9)), "live Sharpe rank": f"{rank} of {len(gt)}"}])),
               f"\nBest Sharpe in the grid: {_n(best['sharpe'])} ({params}). Don't switch to it: "
               "that is exactly the overfitting the next two checks measure.\n\n",
               "### Probability of backtest overfitting (CSCV)\n\n"]
        if "pbo" in pb_:
            md += [f"The months are cut into {pb_['blocks']} blocks of {pb_['block_months']}. For each of the "
                   f"{pb_['combos']} ways to pick half of them, the variant with the best Sharpe on that half "
                   f"is ranked on the other half. Variants that held the same names were counted once "
                   f"({pb_['variants']} distinct).\n\n",
                   _md(pd.DataFrame([{
                       "PBO": _n(pb_["pbo"]), "median in-sample Sharpe": _n(pb_["is_sharpe_median"]),
                       "median out-of-sample Sharpe": _n(pb_["oos_sharpe_median"]),
                       "P(out-of-sample loss)": _p(pb_["p_oos_loss"], 0),
                       "slope out vs in": _n(pb_["degradation_slope"])}])),
                   f"\n{_cap(_reading_pbo(pb_['pbo']))}. A slope near 0 or below means a better "
                   "in-sample Sharpe doesn't carry over.\n\n"]
            if pb_["variants"] < 10:
                md.append(f"Only {pb_['variants']} variants held different names, so this PBO rests on very "
                          "few candidates and is noisy. A wider grid or a bigger universe gives a firmer "
                          "number.\n\n")
        else:
            md.append(f"_not computed: {pb_.get('note')}_\n\n")
        md += ["### Deflated Sharpe ratio\n\n",
               f"Variants are correlated (average {_n(ds['avg_corr'])}), so {ds['variants']} distinct variants "
               f"count as about {ds['effective_variants']:.1f} independent tries. The best of that many "
               f"tries would show a Sharpe of about {_n(ds['sr0_eff'])} by luck alone "
               f"({_n(ds['sr0_all'])} if they were independent).\n\n",
               _md(pd.DataFrame([
                   {"": "live thresholds", "Sharpe": _n(ds["live_sharpe"]), "P(Sharpe > 0), one try": _n(ds["live_psr"]),
                    "DSR, effective tries": _n(ds["live_dsr_eff"]), "DSR, all tries": _n(ds["live_dsr_all"])},
                   {"": "best variant", "Sharpe": _n(ds["best_sharpe"]), "P(Sharpe > 0), one try": _n(ds["best_psr"]),
                    "DSR, effective tries": _n(ds["best_dsr_eff"]), "DSR, all tries": _n(ds["best_dsr_all"])}])),
               f"\n{_cap(_reading_dsr(ds['live_dsr_eff']))}. This only counts the grid. Every "
               "idea you tried and dropped before it is another try.\n"]

    # ---------------------------------------------------------------- 4. Kelly
    md += ["\n## 4. Kelly\n\n",
           "Kelly is the share of capital that makes wealth grow fastest if the backtest's months are "
           "the truth. It is sized for the whole strategy (its months already include how the names "
           "move together), not stock by stock.\n\n",
           _md(pd.DataFrame([{
               "full Kelly": f"{kel['point']:.2f}x", "(mean / variance)": f"{kel['simple']:.2f}x",
               "bootstrap p5": f"{kel['boot'][5]:.2f}x", "p25": f"{kel['boot'][25]:.2f}x",
               "median": f"{kel['boot'][50]:.2f}x", "p75": f"{kel['boot'][75]:.2f}x",
               "recommended": _p(kel["recommended"], 0), "per name": _p(kel["per_name"])}])),
           f"\nRecommended = {cfg.kelly_fraction:g} × the bootstrap's {cfg.kelly_quantile:.0%} quantile, "
           f"capped at {cfg.kelly_max:g}x (no margin). The bootstrap shows how far the estimate itself moves "
           "when the months are drawn again. The lower quartile guards against the backtest flattering "
           "the edge. Halving trades a little growth for much shallower drawdowns. Above 1x the extra "
           f"is borrowed at {_p(cfg.bt_rf + cfg.kelly_borrow_spread)} a year: shown, not advised.\n\n"]
    kt = kel["table"]
    md.append(_md(pd.DataFrame({
        "share of capital": kt["share_of_capital"].map(lambda f: f"{f:.2f}x"), "": kt["label"],
        f"CAGR over {hz}y, 1 in 20": kt["cagr_p5"].map(_p), "median": kt["cagr_median"].map(_p),
        "median worst drawdown": kt["max_dd_median"].map(_p),
        "P(drawdown ≥ 50%)": kt["p_dd_50"].map(lambda x: _p(x, 0)),
        "P(lose money)": kt["p_loss"].map(lambda x: _p(x, 0))})))
    if kel["point"] <= 0:
        md.append("\nFull Kelly is zero: over the backtest the strategy didn't earn more than cash. "
                  "Kelly says don't put money in it.\n")
    if kel["recommended"] < 1:
        md.append(f"\nAt {_p(kel['recommended'], 0)} of capital in the strategy, each of the {cfg.target_names} "
                  f"names gets {_p(kel['per_name'])} of capital instead of {_p(kel['per_name_full'])}. "
                  "The rest stays in cash.\n")
    else:
        md.append(f"\nAt 100% of capital, each of the {cfg.target_names} names gets {_p(kel['per_name'])}, "
                  "as in the backtest.\n")

    # ---------------------------------------------------------------- caveats
    md += ["\n## What this can't tell you\n\n",
           "- **Phases 2 and 3 aren't tested.** The real portfolio also needs the LLM's moat verdict "
           "and the price check. This tests the numbers screen they start from.\n",
           "- **The thresholds were chosen with hindsight.** They were set in 2026 by someone who knew "
           "how the backtest years went, the 2022 inflation rule most of all. The grid checks measure "
           "the variants tried here, not that.\n",
           "- **Price only.** Dividends are left out on both sides, as are taxes.\n",
           "- **Delistings** are sold at the last month-end close. Buyouts often paid a little more, "
           "failures less.\n",
           "- **Monthly marks.** Drawdowns inside a month don't show.\n",
           "- **Judge it going forward.** A backtest can reject a method. It can't prove one.\n"]

    md.append("\n## Settings used\n\n```\n")
    fields = list(dataclasses.asdict(cfg))
    keys = ["min_roic_median", "roic_floor", "min_share_years_above_floor", "min_op_margin_median",
            "max_op_margin_std", "min_margin_change", "min_fcf_conversion", "min_sales_cagr",
            "min_equity_ratio", "max_loss_years", "min_years", "years", "min_avg_traded_value",
            "target_names", "max_weight", "market_proxy"] + fields[fields.index("bt_market_codes"):]
    md += [f"{k} = {getattr(cfg, k)}\n" for k in keys]
    md.append("```\n")
    paths["report"].write_text("".join(md), encoding="utf-8")
    return paths


def _month(m: int) -> str:
    return ["January", "February", "March", "April", "May", "June", "July", "August", "September",
            "October", "November", "December"][m - 1]
