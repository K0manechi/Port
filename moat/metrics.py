"""Per-company numbers that a moat should leave behind in the accounts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

METRIC_COLS = [
    "n_years", "first_fy", "last_fy", "roic_median", "roic_share_above_floor",
    "op_margin_median", "op_margin_std", "margin_pre", "margin_inflation",
    "margin_change", "fcf_conversion", "sales_cagr", "equity_ratio", "loss_years",
    "roe_median", "sales_last", "op_last", "np_last", "shares_out",
]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = b.where(b > 0)
    return a / b


def company_metrics(rows: pd.DataFrame, cfg: Config) -> dict:
    """rows: one company's annual reports, already point-in-time, any order."""
    r = rows.sort_values("fy_end").tail(cfg.years)
    out: dict = {c: np.nan for c in METRIC_COLS}
    out["n_years"] = len(r)
    if r.empty:
        return out
    out["first_fy"] = r["fy_end"].iloc[0].date().isoformat()
    out["last_fy"] = r["fy_end"].iloc[-1].date().isoformat()

    sales, op, np_ = r["Sales"], r["OP"], r["NP"]
    margin = _safe_div(op, sales)

    # After-tax operating profit over total assets minus excess cash (cash
    # above operating_cash_months of sales). Conservative stand-in for ROIC:
    # it still counts every liability and any 政策保有株式 as capital, so true
    # ROIC is higher. Phase 3 recomputes it properly from the 有報.
    excess_cash = (r["CashEq"].fillna(0.0) - r["Sales"] * cfg.operating_cash_months / 12).clip(lower=0)
    capital = r["TA"] - excess_cash
    roic = _safe_div(op * (1 - cfg.tax_rate), capital)
    roic_ok = roic.dropna()
    if len(roic_ok):
        out["roic_median"] = float(roic_ok.median())
        out["roic_share_above_floor"] = float((roic_ok >= cfg.roic_floor).mean())

    m = margin.dropna()
    if len(m):
        out["op_margin_median"] = float(m.median())
        out["op_margin_std"] = float(m.std(ddof=1)) if len(m) > 1 else 0.0

    # Pricing power: did margins hold once costs started rising in 2022?
    fy = r["fy_end"]
    p0, p1 = (pd.Timestamp(x) for x in cfg.pre_inflation)
    i0, i1 = (pd.Timestamp(x) for x in cfg.inflation)
    pre = margin[(fy >= p0) & (fy <= p1)].dropna()
    inf = margin[(fy >= i0) & (fy <= i1)].dropna()
    if len(pre) >= cfg.min_years_each_side and len(inf) >= cfg.min_years_each_side:
        out["margin_pre"] = float(pre.mean())
        out["margin_inflation"] = float(inf.mean())
        out["margin_change"] = out["margin_inflation"] - out["margin_pre"]

    fcf = (r["CFO"] + r["CFI"]) / np_.where(np_ > 0)
    fcf = fcf.dropna()
    if len(fcf):
        out["fcf_conversion"] = float(fcf.median())

    s0, s1 = sales.iloc[0], sales.iloc[-1]
    span = (fy.iloc[-1] - fy.iloc[0]).days / 365.25
    if span >= 1 and s0 > 0 and s1 > 0:
        out["sales_cagr"] = float((s1 / s0) ** (1 / span) - 1)

    eqar = r["EqAR"].dropna()
    if len(eqar):
        out["equity_ratio"] = float(eqar.iloc[-1])
    else:
        ratio = _safe_div(r["ShEq"], r["TA"]).dropna()
        if len(ratio):
            out["equity_ratio"] = float(ratio.iloc[-1])

    out["loss_years"] = int((np_.dropna() <= 0).sum())
    roe = _safe_div(np_, r["ShEq"]).dropna()
    if len(roe):
        out["roe_median"] = float(roe.median())

    last = r.iloc[-1]
    out["sales_last"] = last["Sales"]
    out["op_last"] = last["OP"]
    out["np_last"] = last["NP"]
    if pd.notna(last.get("ShOutFY")):
        out["shares_out"] = last["ShOutFY"] - (last["TrShFY"] if pd.notna(last.get("TrShFY")) else 0.0)
    return out


def all_metrics(annual: pd.DataFrame, codes, cfg: Config) -> pd.DataFrame:
    groups = dict(tuple(annual.groupby("Code"))) if not annual.empty else {}
    rows = []
    for code in codes:
        g = groups.get(code)
        m = company_metrics(g, cfg) if g is not None else {c: np.nan for c in METRIC_COLS} | {"n_years": 0}
        m["code"] = code
        rows.append(m)
    return pd.DataFrame(rows, columns=["code"] + METRIC_COLS)
