"""Command line.

  python -m moat demo                          synthetic data, no key needed
  python -m moat fetch  --asof 2026-11-26      download to data/raw (needs JQUANTS_API_KEY)
  python -m moat screen --asof 2026-11-26      run on the cache, write out/
  python -m moat screen --asof 2026-11-26 --known known_moats.txt
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import pandas as pd

from .config import Config
from .demo import ASOF as DEMO_ASOF, make_demo
from .fundamentals import parse_bars, parse_fins, parse_master
from .jquants import (JQuants, JQuantsError, api_key_from_env, cached_bars_window,
                      cached_fins, cached_master)
from .screen import known_moat_check, read_known, run_screen, write_outputs
from .universe import base_universe


def _print_summary(funnel: dict, paths: dict) -> None:
    print("funnel:")
    for k, v in funnel.items():
        print(f"  {k:<22} {v}")
    for k, p in paths.items():
        print(f"{k:>10}: {p}")


def cmd_demo(args, cfg: Config) -> int:
    master, fins, bars, _ = make_demo()
    m, f, b = parse_master(master), parse_fins(fins), parse_bars(bars)
    result, funnel = run_screen(m, f, b, DEMO_ASOF, cfg)
    known = known_moat_check(result, m, ["10010", "10020", "20010", "40010"])
    paths = write_outputs(result, funnel, DEMO_ASOF, cfg, known=known, tag="demo_")
    _print_summary(funnel, paths)
    return 0


def cmd_fetch(args, cfg: Config) -> int:
    client = JQuants(api_key_from_env(), cfg)
    print(f"master as of {args.asof} ...")
    master = parse_master(cached_master(cfg, args.asof, client))
    uni = base_universe(master, cfg)
    print(f"  {len(master)} listed, {len(uni)} Prime ex-financials")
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
    args = p.parse_args(argv)
    cfg = Config()
    pd.set_option("display.width", 200)
    try:
        return {"demo": cmd_demo, "fetch": cmd_fetch, "screen": cmd_screen}[args.cmd](args, cfg)
    except (FileNotFoundError, JQuantsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
