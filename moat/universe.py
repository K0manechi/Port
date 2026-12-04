"""Which companies get screened at all."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Config
from .fundamentals import norm_code


def read_code_list(path: str | None) -> set[str]:
    """One 4- or 5-digit code per line, # starts a comment. Missing file: empty."""
    if not path or not Path(path).exists():
        return set()
    codes = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            codes.add(norm_code(line.split()[0]))
    return codes


def base_universe(master: pd.DataFrame, cfg: Config, funnel: dict | None = None) -> pd.DataFrame:
    """Prime market. Financials always out (rule 6). Avoided sectors out unless
    allow-listed (Step 0). Hand-excluded codes always out."""
    allow = read_code_list(cfg.allow_codes_file)
    exclude = read_code_list(cfg.exclude_codes_file)
    m = master[master["market"].isin(cfg.market_codes)]
    if funnel is not None:
        funnel["prime"] = len(m)
    m = m[~m["s33"].isin(cfg.exclude_s33)]
    if funnel is not None:
        funnel["ex_financials"] = len(m)
    m = m[~m["s33"].isin(cfg.avoid_s33) | m["code"].isin(allow)]
    m = m[~m["code"].isin(exclude)]
    if funnel is not None:
        funnel["ex_avoided_sectors_and_codes"] = len(m)
    return m.reset_index(drop=True)


def liquidity(bars: pd.DataFrame, asof: str | pd.Timestamp, cfg: Config) -> pd.DataFrame:
    """Average traded value and last close over the last liquidity_days on or before asof."""
    if bars.empty:
        return pd.DataFrame(columns=["code", "avg_traded_value", "last_close", "n_price_days"])
    b = bars[bars["date"] <= pd.Timestamp(asof)]
    days = sorted(b["date"].unique())[-cfg.liquidity_days:]
    b = b[b["date"].isin(days)].sort_values(["code", "date"])
    g = b.groupby("code")
    return pd.DataFrame({
        "avg_traded_value": g["traded_value"].mean(),
        "last_close": g["close"].last(),
        "n_price_days": g["date"].count(),
    }).reset_index()
