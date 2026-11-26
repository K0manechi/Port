"""Which companies get screened at all."""

from __future__ import annotations

import pandas as pd

from .config import Config


def base_universe(master: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Prime market, financials removed (rule 6)."""
    m = master[master["market"].isin(cfg.market_codes)]
    m = m[~m["s33"].isin(cfg.exclude_s33)]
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
