"""Command line.

  python -m moat demo                          synthetic data, no key needed
  python -m moat fetch  --asof 2026-11-26      download to data/raw (needs JQUANTS_API_KEY)
  python -m moat screen --asof 2026-11-26      run on the cache, write out/
  python -m moat screen --asof 2026-11-26 --known known_moats.txt
  python -m moat read   --asof 2026-11-26      Phase 2 (needs EDINET_API_KEY, ANTHROPIC_API_KEY)
  python -m moat portfolio --asof 2026-11-26   Phase 3 (uses both keys if set, else the cache)
  python -m moat backtest --start 2016         backtest, Monte Carlo, overfitting and Kelly
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import shutil
import sys

from pathlib import Path

import pandas as pd

from .backtest import load_history
from .backtest_report import analyse, write_backtest
from .config import Config
from .demo import (ASOF as DEMO_ASOF, DEMO_BUCKETS, demo_history, demo_prices, fake_answer, make_demo,
                   make_edinet_demo)
from .edinet import Edinet, EdinetError, edinet_key_from_env
from .fundamentals import annual_reports, parse_bars, parse_fins, parse_master, parse_prices
from .jquants import (JQuants, JQuantsError, api_key_from_env, cached_bars_range,
                      cached_bars_window, cached_fins, cached_master)
from .phase2 import LookaheadError, check_asof, load_candidates, run_from_sources, write_phase2
from .phase3 import (build_portfolio, load_details, load_phase_outputs, read_pairs, run_phase3,
                     write_phase3)
from .reader import AnthropicReader, FakeReader
from .screen import known_moat_check, read_known, run_screen, write_outputs
from .universe import base_universe


def _print_summary(funnel: dict, paths: dict) -> None:
    print("funnel:")
    for k, v in funnel.items():
        print(f"  {k:<22} {v}")
    for k, p in paths.items():
        print(f"{k:>10}: {p}")


def cmd_demo(args, cfg: Config) -> int:
    base = cfg
    print("Phase 1, synthetic market")
    master, fins, bars, kinds = make_demo()
    m, f, b = parse_master(master), parse_fins(fins), parse_bars(bars)
    result, funnel = run_screen(m, f, b, DEMO_ASOF, cfg)
    known = known_moat_check(result, m, ["10010", "10020", "20010", "40010"])
    paths = write_outputs(result, funnel, DEMO_ASOF, cfg, known=known, tag="demo_")
    _print_summary(funnel, paths)

    print("\nPhase 2, synthetic 有報 and a fake LLM")
    demo_cfg = dataclasses.replace(cfg, data_dir=str(Path(cfg.data_dir, "demo")), edinet_pause_s=0.0)
    shutil.rmtree(demo_cfg.data_dir, ignore_errors=True)
    candidates = load_candidates(cfg, DEMO_ASOF, tag="demo_")
    df, evidence, funnel2 = run_from_sources(demo_cfg, DEMO_ASOF, candidates,
                                             make_edinet_demo(kinds), FakeReader(fake_answer(kinds)))
    _print_summary(funnel2, write_phase2(df, evidence, funnel2, DEMO_ASOF, cfg, tag="demo_"))

    print("\nPhase 3, synthetic 有報 numbers and prices")
    cfg = dataclasses.replace(cfg, capital=30_000_000.0)  # demo share prices are high
    screen, moat_df = load_phase_outputs(cfg, DEMO_ASOF, tag="demo_")
    edinet = make_edinet_demo(kinds)
    details = load_details(demo_cfg, DEMO_ASOF, moat_df["code"].tolist(), edinet)
    annual = annual_reports(f, DEMO_ASOF)
    table, funnel3 = run_phase3(screen, moat_df, annual, details, cfg, buckets=DEMO_BUCKETS)
    prices = parse_prices(demo_prices(moat_df["code"].tolist(), DEMO_BUCKETS))
    result = build_portfolio(table, cfg, lambda codes: prices[prices["code"].isin(codes)], DEMO_ASOF)
    known = ["10010", "10020", "10060", "20010", "40010"]
    _print_summary(funnel3, write_phase3(table, funnel3, result, DEMO_ASOF, cfg, known=known,
                                         screen=screen, tag="demo_"))

    print("\nBacktest, Monte Carlo, overfitting and Kelly, synthetic prices from 2020")
    bt_cfg = dataclasses.replace(base, bt_min_enough=10)  # the demo market has 25 companies
    paths = write_backtest(*analyse(demo_history(bt_cfg), bt_cfg), bt_cfg, tag="demo_", synthetic=True)
    for k, path in paths.items():
        print(f"{k:>10}: {path}")
    return 0


def cmd_fetch(args, cfg: Config) -> int:
    client = JQuants(api_key_from_env(), cfg)
    print(f"master as of {args.asof} ...")
    master = parse_master(cached_master(cfg, args.asof, client))
    uni = base_universe(master, cfg)
    print(f"  {len(master)} listed, {len(uni)} Prime after sector and code exclusions")
    print(f"prices, last {cfg.liquidity_days} trading days ...")
    cached_bars_window(cfg, args.asof, cfg.liquidity_days, client)
    print(f"fins/summary for {len(uni)} companies (one request each, cached) ...")
    cached_fins(cfg, uni["code"], client, refresh=args.refresh, progress=True)
    print("done. Next: python -m moat screen --asof", args.asof)
    return 0


def cmd_screen(args, cfg: Config) -> int:
    master = parse_master(cached_master(cfg, args.asof))
    uni = base_universe(master, cfg)
    fins = parse_fins(cached_fins(cfg, uni["code"]))
    bars = parse_bars(cached_bars_window(cfg, args.asof, cfg.liquidity_days))
    result, funnel = run_screen(master, fins, bars, args.asof, cfg)
    if not fins.empty and funnel["enough_history"] == 0:
        # Most likely the DocType or CurPerType strings differ from what
        # annual_reports() expects. Show what came back so it can be fixed.
        print("warning: no company has enough annual reports. DocType / CurPerType seen:")
        print(fins.groupby(["CurPerType", "DocType"]).size().sort_values(ascending=False).head(15))
    known_codes = read_known(args.known)
    known = known_moat_check(result, master, known_codes) if known_codes else None
    paths = write_outputs(result, funnel, args.asof, cfg, known=known)
    _print_summary(funnel, paths)
    return 0


def cmd_read(args, cfg: Config) -> int:
    cfg = dataclasses.replace(cfg, llm_runs=args.runs, llm_model=args.model)
    check_asof(args.asof, cfg, args.allow_past)
    candidates = load_candidates(cfg, args.asof)
    if args.limit:
        candidates = candidates.head(args.limit)
    print(f"{len(candidates)} candidates from the Phase 1 screen ({', '.join(cfg.phase2_statuses)})")
    client = Edinet(edinet_key_from_env(), cfg)
    reader = AnthropicReader(cfg.llm_model, cfg.llm_max_tokens)
    df, evidence, funnel = run_from_sources(cfg, args.asof, candidates, client, reader, progress=True)
    _print_summary(funnel, write_phase2(df, evidence, funnel, args.asof, cfg))
    return 0


def cmd_portfolio(args, cfg: Config) -> int:
    cfg = dataclasses.replace(cfg, capital=args.capital, jgb10y=args.jgb10y)
    screen, moat_df = load_phase_outputs(cfg, args.asof)
    codes = moat_df["code"].tolist()
    jq_key, ed_key = api_key_from_env(), edinet_key_from_env()
    jq = JQuants(jq_key, cfg) if jq_key else None
    ed = Edinet(ed_key, cfg) if ed_key else None
    if ed is None:
        print("EDINET_API_KEY not set: using cached 有報 only")
    annual = annual_reports(parse_fins(cached_fins(cfg, codes)), args.asof)
    details = load_details(cfg, args.asof, codes, ed, progress=True)
    previous = set()
    if args.previous:
        prev = pd.read_csv(args.previous, dtype={"code": str}, encoding="utf-8-sig")
        previous = set(prev["code"])
    table, funnel = run_phase3(screen, moat_df, annual, details, cfg,
                               reviewed=read_pairs(cfg.reviewed_file, "verdict"),
                               buckets=read_pairs(cfg.buckets_file, "bucket"), previous=previous)
    start = (pd.Timestamp(args.asof) - pd.Timedelta(weeks=cfg.corr_weeks + 2)).date().isoformat()

    def prices(codes):
        if jq is None:
            print("JQUANTS_API_KEY not set: using cached price history only")
        return parse_prices(cached_bars_range(cfg, codes, start, args.asof, jq))

    result = build_portfolio(table, cfg, prices, args.asof, previous)
    known = read_known(args.known)
    _print_summary(funnel, write_phase3(table, funnel, result, args.asof, cfg, known=known, screen=screen))
    return 0


def cmd_backtest(args, cfg: Config) -> int:
    cfg = dataclasses.replace(cfg, mc_paths=args.paths, mc_random_portfolios=args.random,
                              mc_seed=args.seed, bt_cost_bp=args.cost_bp, bt_rf=args.rf)
    key = api_key_from_env()
    client = JQuants(key, cfg) if key else None
    if client is None:
        print("JQUANTS_API_KEY not set: using cached data only")
    h = load_history(cfg, args.start, args.end, client, progress=True)
    b, mc, rnd, grid, kel = analyse(h, cfg, grid=not args.no_grid, progress=True)
    s = b.stats
    print(f"CAGR {s.loc['strategy', 'cagr']:.1%}, TOPIX {s.loc['benchmark', 'cagr']:.1%}, "
          f"equal-weight universe {s.loc['universe', 'cagr']:.1%}")
    for k, path in write_backtest(b, mc, rnd, grid, kel, cfg).items():
        print(f"{k:>10}: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m moat", description="TCI-style moat screen, Japan")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="run on synthetic data")
    today = dt.date.today().isoformat()
    f = sub.add_parser("fetch", help="download J-Quants data to data/raw")
    f.add_argument("--asof", default=today)
    f.add_argument("--refresh", action="store_true", help="re-download fins/summary")
    s = sub.add_parser("screen", help="run the screen on cached data")
    s.add_argument("--asof", default=today)
    s.add_argument("--known", help="file of codes you believe have moats, one per line")
    r = sub.add_parser("read", help="Phase 2: read the 有報 of the Phase 1 shortlist with an LLM")
    r.add_argument("--asof", default=today)
    r.add_argument("--runs", type=int, default=Config.llm_runs, help="reads per filing")
    r.add_argument("--model", default=Config.llm_model)
    r.add_argument("--limit", type=int, default=0, help="only the first N candidates (try 5 first)")
    r.add_argument("--allow-past", action="store_true",
                   help="allow an old asof. The read will know the future, so don't treat it as a test.")
    q = sub.add_parser("portfolio", help="Phase 3: price check, score and portfolio")
    q.add_argument("--asof", default=today)
    q.add_argument("--capital", type=float, default=Config.capital, help="yen, for rounding to lots")
    q.add_argument("--jgb10y", type=float, default=Config.jgb10y, help="10-year JGB yield, e.g. 0.029")
    q.add_argument("--previous", help="last portfolio CSV, for the holder bonus and sell triggers")
    q.add_argument("--known", help="file of codes you believe have moats")
    b = sub.add_parser("backtest", help="backtest the Phase 1 screen, then Monte Carlo, "
                                        "overfitting checks and Kelly sizing")
    b.add_argument("--start", type=int, default=2016,
                   help="first rebalance year. Needs min_years of results before it")
    b.add_argument("--end", default=today, help="last day of prices to use")
    b.add_argument("--paths", type=int, default=Config.mc_paths, help="bootstrap paths")
    b.add_argument("--random", type=int, default=Config.mc_random_portfolios, help="random portfolios")
    b.add_argument("--seed", type=int, default=Config.mc_seed)
    b.add_argument("--cost-bp", type=float, default=Config.bt_cost_bp, help="cost per yen traded, bp")
    b.add_argument("--rf", type=float, default=Config.bt_rf, help="yearly cash rate, e.g. 0.005")
    b.add_argument("--no-grid", action="store_true", help="skip the threshold grid (overfitting checks)")
    args = p.parse_args(argv)
    cfg = Config()
    pd.set_option("display.width", 200)
    try:
        cmds = {"demo": cmd_demo, "fetch": cmd_fetch, "screen": cmd_screen, "read": cmd_read,
                "portfolio": cmd_portfolio, "backtest": cmd_backtest}
        return cmds[args.cmd](args, cfg)
    except (FileNotFoundError, JQuantsError, EdinetError, LookaheadError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
