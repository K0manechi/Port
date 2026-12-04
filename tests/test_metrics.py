import math

import pandas as pd

from moat.config import Config
from moat.metrics import company_metrics


def _rows(margins, sales0=100.0, growth=0.10, np_ratio=0.7, eqar=0.5, start_year=2017):
    rows, sales = [], sales0
    for i, m in enumerate(margins):
        op = sales * m
        np_ = op * np_ratio
        rows.append({"fy_end": pd.Timestamp(f"{start_year + i}-03-31"), "Sales": sales, "OP": op,
                     "NP": np_, "TA": 200.0, "CashEq": 40.0, "ShEq": 100.0, "EqAR": eqar,
                     "CFO": np_ * 1.2, "CFI": -np_ * 0.3, "ShOutFY": 1000.0, "TrShFY": 100.0})
        sales *= 1 + growth
    return pd.DataFrame(rows)


def test_metrics_by_hand():
    # FY ends 2017-03 .. 2026-03. Pre-inflation window: FY2019-03, 2020-03, 2021-03.
    # Inflation window: FY2023-03 .. 2026-03.
    margins = [0.20] * 6 + [0.25] * 4
    r = _rows(margins)
    cfg = Config()
    m = company_metrics(r, cfg)
    assert m["n_years"] == 10
    assert math.isclose(m["margin_pre"], 0.20)
    assert math.isclose(m["margin_inflation"], 0.25)
    assert math.isclose(m["margin_change"], 0.05)
    # FCF conversion: (1.2 - 0.3) = 0.9 every year
    assert math.isclose(m["fcf_conversion"], 0.9)
    # Sales grow exactly 10% a year; the span is 9 years (+ leap days)
    span = (pd.Timestamp("2026-03-31") - pd.Timestamp("2017-03-31")).days / 365.25
    assert math.isclose(m["sales_cagr"], 1.1 ** (9 / span) - 1, rel_tol=1e-9)
    assert m["loss_years"] == 0
    assert m["equity_ratio"] == 0.5
    assert m["shares_out"] == 900.0
    # ROIC proxy in year 1: excess cash = 40 - 100 * 2/12 = 23.3, so 14 / 176.7 = 0.079
    first = 100 * 0.20 * 0.7 / (200 - (40 - 100 * 2 / 12))
    assert m["roic_median"] > first   # sales grow, assets don't


def test_window_keeps_only_the_last_n_years():
    r = _rows([0.1] * 12, start_year=2015)
    cfg = Config(years=10)
    m = company_metrics(r, cfg)
    assert m["n_years"] == 10 and m["first_fy"] == "2017-03-31"


def test_pricing_power_needs_two_years_each_side():
    r = _rows([0.2, 0.2, 0.2], start_year=2023)  # inflation years only
    m = company_metrics(r, Config())
    assert math.isnan(m["margin_change"])
