"""Command line.

  python -m moat demo                          synthetic data, no key needed
  python -m moat fetch  --asof 2026-11-26      download to data/raw (needs JQUANTS_API_KEY)
  python -m moat screen --asof 2026-11-26      run on the cache, write out/
  python -m moat screen --asof 2026-11-26 --known known_moats.txt
  python -m moat read   --asof 2026-11-26      Phase 2 (needs EDINET_API_KEY, ANTHROPIC_API_KEY)
  python -m moat portfolio --asof 2026-11-26   Phase 3 (uses both keys if set, else the cache)
  python -m moat paper start  --asof 2026-11-26   Phase 4: open the paper book
  python -m moat paper review --asof 2027-07-15   Phase 4: the July review
  python -m moat paper report                     Phase 4: mark to market, scorecard
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import shutil
import sys

from pathlib import Path

import pandas as pd

from .config import Config
from .demo import (ASOF as DEMO_ASOF, DEMO_BUCKETS, demo_paper_prices, demo_prices, fake_answer,
                   make_demo, make_edinet_demo)
from .edinet import Edinet, EdinetError, edinet_key_from_env
from .fundamentals import (annual_reports, parse_bars, parse_closes, parse_fins, parse_master,
                           parse_prices)
from .jquants import (JQuants, JQuantsError, api_key_from_env, cached_bars_range,
                      cached_bars_window, cached_fins, cached_master)
from .paper import (Panel, PaperError, append_ledger, build_report, check_previous_used, check_review,
                    holding_codes, load_ledger, load_portfolio_outputs, load_snapshots, review_book,
                    save_snapshot, sell_notes, start_book, write_paper_report)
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

    print("\nPhase 4, a paper book on made-up prices for the year after")
    pcfg = dataclasses.replace(cfg, paper_dir=str(Path(demo_cfg.data_dir, "paper")))
    levels = dict(zip(table["code"], table["last_close"].fillna(1000.0)))
    prices4 = parse_closes(demo_paper_prices(levels, kinds))
    panel = Panel(prices4)
    port = result["portfolio"]
    append_ledger(pcfg, start_book(port, panel, DEMO_ASOF, cfg.capital, pcfg))
    save_snapshot(pcfg, DEMO_ASOF, table, port)
    # July: re-reading moat-1's 有報 comes back weak, a sell trigger. moat-7, held
    # back last time by the 2-name bucket cap, takes its place. (The demo reuses
    # the 2026 numbers for everything else.)
    review = "2027-07-15"
    ledger = load_ledger(pcfg)
    check_review(ledger, review, pcfg)
    held = holding_codes(ledger)
    table2, _ = run_phase3(screen, moat_df, annual, details, cfg, reviewed={"10010": "weak"},
                           buckets=DEMO_BUCKETS, previous=held)
    port2 = build_portfolio(table2, cfg, None, review, held)["portfolio"]
    append_ledger(pcfg, review_book(ledger, port2, panel, review, pcfg,
                                    sell_notes(held, port2["code"], table2)))
    save_snapshot(pcfg, review, table2, port2)
    mark = "2027-11-30"
    rep = build_report(load_ledger(pcfg), Panel(prices4, upto=mark), mark, load_snapshots(pcfg), pcfg)
    _print_paper(rep, write_paper_report(rep, pcfg, tag="demo_"))
    print(f"    ledger: {Path(pcfg.paper_dir, 'ledger.csv')}")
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
    if args.previous and Path(args.previous).is_dir():  # the paper book: what it holds now
        previous = holding_codes(load_ledger(dataclasses.replace(cfg, paper_dir=args.previous)))
    elif args.previous:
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


def _print_paper(rep: dict, paths: dict) -> None:
    for _, r in rep["facts"].iterrows():
        print(f"  {r['']:<12} {r['value']}")
    for _, r in rep["summary"].iterrows():
        print(f"  {r['']:<36} book {r['book']:>7}  TOPIX ETF {r['TOPIX ETF (1306)']:>7}")
    for k, p in paths.items():
        print(f"{k:>10}: {p}")


def _paper_closes(cfg: Config, codes, start: str, end: str, client) -> pd.DataFrame:
    codes = sorted(set(codes) - {cfg.market_proxy}) + [cfg.market_proxy]
    return parse_closes(cached_bars_range(cfg, codes, start, end, client))


def _print_trades(rows: pd.DataFrame) -> None:
    for _, r in rows.iterrows():
        if r["side"] in ("buy", "sell"):
            print(f"  {r['trade_date']} {r['side']:<4} {r['code'][:4]} {r['name']:<16} "
                  f"{int(r['shares']):>8,} @ {r['price']:,.1f}  {r['note']}")
        elif r["side"] == "skip":
            print(f"  {r['trade_date']} skip {r['code'][:4]} {r['name']:<16} {r['note']}")
        elif r["side"] == "review":
            print(f"  {r['trade_date']} {r['note']}")
    if len(rows):
        print(f"  cash after: {rows['cash_after'].iloc[-1]:,.0f} yen")


def cmd_paper(args, cfg: Config) -> int:
    jq_key = api_key_from_env()
    jq = JQuants(jq_key, cfg) if jq_key else None
    if jq is None:
        print("JQUANTS_API_KEY not set: using cached prices only")
    today = dt.date.today().isoformat()
    ledger = load_ledger(cfg)

    if args.action == "start":
        check_asof(args.asof, cfg, args.allow_past)
        if not ledger.empty:
            raise PaperError(f"{cfg.paper_dir}/ledger.csv already exists. A book is opened once; "
                             "after that it changes only through `paper review`.")
        port, table = load_portfolio_outputs(cfg, args.asof)
        prices = _paper_closes(cfg, port["code"], args.asof, today, jq)
        rows = start_book(port, Panel(prices), args.asof, args.capital, cfg)
        save_snapshot(cfg, args.asof, table, port)
        print(f"paper book opened at the first close after {args.asof}:")
    elif args.action == "review":
        check_asof(args.asof, cfg, args.allow_past)
        check_review(ledger, args.asof, cfg, args.off_cycle)
        port, table = load_portfolio_outputs(cfg, args.asof)
        held = holding_codes(ledger)
        check_previous_used(held, table)
        start = (pd.Timestamp(ledger["trade_date"].iloc[0]) - pd.Timedelta(days=7)).date().isoformat()
        prices = _paper_closes(cfg, held | set(port["code"]), start, today, jq)
        rows = review_book(ledger, port, Panel(prices), args.asof, cfg,
                           sell_notes(held, port["code"], table), off_cycle=args.off_cycle)
        save_snapshot(cfg, args.asof, table, port)
        print(f"review of {args.asof}:")
    else:
        if ledger.empty:
            raise PaperError("no paper book yet. Open one with `python -m moat paper start --asof <date>`.")
        snaps = load_snapshots(cfg)
        codes = set(ledger.loc[ledger["side"].isin(["buy", "sell"]), "code"])
        for sn in snaps:
            codes |= set(sn["table"]["code"])
        start = (pd.Timestamp(ledger["review"].iloc[0]) - pd.Timedelta(days=7)).date().isoformat()
        prices = _paper_closes(cfg, codes, start, args.date, jq)
        rep = build_report(ledger, Panel(prices, upto=args.date), args.date, snaps, cfg)
        _print_paper(rep, write_paper_report(rep, cfg))
        return 0
    _print_trades(rows)
    print(f"    ledger: {append_ledger(cfg, rows)}")
    print("Commit the paper/ folder now, so the record carries the date it was made.")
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
    pp = sub.add_parser("paper", help="Phase 4: the paper portfolio, reviewed every July")
    ps = pp.add_subparsers(dest="action", required=True)
    a = ps.add_parser("start", help="open the book from out/portfolio_<asof>.csv")
    a.add_argument("--asof", default=today)
    a.add_argument("--capital", type=float, default=Config.capital, help="yen")
    b = ps.add_parser("review", help="the July review: rebalance to out/portfolio_<asof>.csv")
    b.add_argument("--asof", default=today)
    b.add_argument("--off-cycle", action="store_true",
                   help="review outside July, or a second time in a year. The ledger says so.")
    for x in (a, b):
        x.add_argument("--allow-past", action="store_true",
                       help="allow an old asof. The Phase 2 reads behind it knew the future.")
    c = ps.add_parser("report", help="mark the book to market, with the scorecard")
    c.add_argument("--date", default=today)
    args = p.parse_args(argv)
    cfg = Config()
    pd.set_option("display.width", 200)
    try:
        cmds = {"demo": cmd_demo, "fetch": cmd_fetch, "screen": cmd_screen, "read": cmd_read,
                "portfolio": cmd_portfolio, "paper": cmd_paper}
        return cmds[args.cmd](args, cfg)
    except (FileNotFoundError, JQuantsError, EdinetError, LookaheadError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
