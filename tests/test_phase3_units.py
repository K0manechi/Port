import io
import math
import zipfile

import numpy as np
import pandas as pd
import pytest

from moat.config import Config
from moat.facts import facts_from_csv_zip, facts_from_xbrl_zip, filing_years, governance, merge_filings
from moat.fundamentals import parse_master
from moat.portfolio import apply_caps, correlation_report, to_lots, weekly_returns
from moat.universe import base_universe
from moat.valuation import dcf_value, implied_growth


# ---------------------------------------------------------------- Step 3

@pytest.mark.parametrize("g", [-0.10, 0.0, 0.04, 0.15])
def test_reverse_dcf_round_trip(g):
    ev = dcf_value(100.0, g, 0.08, 0.01, 10)
    assert math.isclose(implied_growth(ev, 100.0, 0.08, 0.01, 10), g, abs_tol=1e-9)


def test_reverse_dcf_edges():
    assert math.isnan(implied_growth(1000, -5, 0.08, 0.01))   # no FCF: no growth explains it
    assert implied_growth(1, 100, 0.08, 0.01) == -0.5          # absurdly cheap: clipped
    assert implied_growth(1e12, 100, 0.08, 0.01) == 1.0        # absurdly dear: clipped
    with pytest.raises(ValueError):
        implied_growth(1000, 100, 0.01, 0.02)


# ---------------------------------------------------------------- 有報 facts

def _csv(rows):
    header = ["要素ID", "項目名", "コンテキストID", "値"]
    text = "\n".join("\t".join(r) for r in [header] + rows)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL_TO_CSV/jpcrp030000-asr-001.csv", text.encode("utf-16"))
    return buf.getvalue()


def test_ifrs_elements_and_label_fallback():
    data = _csv([
        ["jpigp_cor:NetCashProvidedByUsedInOperatingActivitiesIFRS", "営業CF", "CurrentYearDuration", "500"],
        ["jpigp_cor:PurchaseOfPropertyPlantAndEquipmentInvCFIFRS", "x", "CurrentYearDuration", "-120"],
        ["jpcrp030000-asr_E1-000:OwnDepreciation", "減価償却費及び償却費", "CurrentYearDuration", "100"],
        ["jpigp_cor:BondsAndBorrowingsNCLIFRS", "社債及び借入金", "CurrentYearInstant", "300"],
        ["jpigp_cor:BondsAndBorrowingsCLIFRS", "社債及び借入金", "CurrentYearInstant", "50"],
        ["jpigp_cor:BondsAndBorrowingsNCLIFRS", "社債及び借入金", "Prior1YearInstant", "280"],
    ])
    cur, prior = filing_years(facts_from_csv_zip(data), "2026-12-31")
    assert cur["fy_end"] == "2026-12-31" and prior["fy_end"] == "2025-12-31"
    assert cur["cfo"] == 500 and cur["capex_ppe"] == 120 and cur["da"] == 100
    assert cur["debt"] == 350 and prior["debt"] == 280
    assert cur["investment_securities"] is None


def test_xbrl_numbers_scale_sign_and_nil():
    html = ('<html><body>'
            '<ix:nonFraction name="jppfs_cor:NetCashProvidedByUsedInOperatingActivities" '
            'contextRef="CurrentYearDuration" scale="6">1,234</ix:nonFraction>'
            '<ix:nonFraction name="jppfs_cor:PurchaseOfPropertyPlantAndEquipmentInvCF" '
            'contextRef="CurrentYearDuration" scale="3" sign="-">５００</ix:nonFraction>'
            '<ix:nonFraction name="jppfs_cor:ShortTermLoansPayable" contextRef="CurrentYearInstant" '
            'format="ixt:fixed-zero">－</ix:nonFraction>'
            "</body></html>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL/PublicDoc/0101010_honbun_ixbrl.htm", html)
    cur, _ = filing_years(facts_from_xbrl_zip(buf.getvalue()), "2026-03-31")
    assert cur["cfo"] == 1_234_000_000 and cur["capex_ppe"] == 500_000 and cur["debt"] == 0


def test_governance_regexes():
    f = [{"element": "x", "label": "", "context": "FilingDateInstant",
          "value": "役員一覧 男性 １１名　女性 ２名（役員のうち女性の比率15.4％）当社の社外取締役は五名であります。"}]
    g = governance(f)
    assert g == {"outside_directors": 5, "officers": 13, "has_parent": False}
    f[0]["value"] += " 関係会社の状況 （親会社） 株式会社サンプル 東京都"
    assert governance(f)["has_parent"] is True


def test_later_filing_wins_year_by_year():
    old = [{"fy_end": "2025-03-31", "cfo": 1.0, "da": 5.0}, {"fy_end": "2024-03-31", "cfo": 0.5, "da": 4.0}]
    new = [{"fy_end": "2026-03-31", "cfo": 2.0, "da": 6.0}, {"fy_end": "2025-03-31", "cfo": 1.1, "da": None}]
    m = merge_filings([("2025-06-26", old), ("2026-06-25", new)]).set_index("fy_end")
    assert m.loc["2025-03-31", "cfo"] == 1.1     # restated in the newer filing
    assert m.loc["2025-03-31", "da"] == 5.0      # newer filing blank: keep the older figure
    assert list(m.index) == ["2024-03-31", "2025-03-31", "2026-03-31"]


# ---------------------------------------------------------------- Step 0

def test_step0_sector_and_code_lists(tmp_path):
    master = parse_master([
        {"Code": c, "CoName": c, "S33": s, "Mkt": "0111"} for c, s in
        [("10010", "3650"), ("20010", "3700"), ("30010", "3700"), ("40010", "5250"),
         ("50010", "7050"), ("60010", "6100")]])
    (tmp_path / "allow.txt").write_text("3001  # a parts maker, not a carmaker\n7050\n", encoding="utf-8")
    (tmp_path / "exclude.txt").write_text("4001  # an ad agency\n", encoding="utf-8")
    cfg = Config(allow_codes_file=str(tmp_path / "allow.txt"), exclude_codes_file=str(tmp_path / "exclude.txt"))
    funnel = {}
    u = base_universe(master, cfg, funnel)
    assert set(u["code"]) == {"10010", "30010"}  # bank stays out even if listed in allow
    assert funnel == {"prime": 6, "ex_financials": 5, "ex_avoided_sectors_and_codes": 2}


# ---------------------------------------------------------------- Step 6

def _caps(w, b, o, **kw):
    cfg = Config(**kw)
    idx = [f"c{i}" for i in range(len(w))]
    return apply_caps(pd.Series(w, index=idx), pd.Series(b, index=idx), pd.Series(o, index=idx), cfg)


def test_position_cap_with_few_names_leaves_cash():
    w, cash, bound = _caps([1 / 3] * 3, ["a", "b", "c"], [0.1] * 3)
    assert (w <= 0.2 + 1e-9).all() and math.isclose(cash, 0.4) and "position" in bound


def test_bucket_cap_moves_weight_to_other_buckets():
    w, cash, bound = _caps([0.1] * 10, ["a"] * 4 + list("bcdefg"), [0.1] * 10)
    assert math.isclose(w[:4].sum(), 0.3) and math.isclose(w.sum() + cash, 1.0)
    assert cash < 1e-9 and "bucket" in bound


def test_overseas_cap_shifts_toward_domestic_names():
    ovs = [0.9] * 6 + [0.1] * 4  # equal weights: 58% overseas
    w, cash, bound = _caps([0.1] * 10, list("abcdefghij"), ovs)
    assert (w * pd.Series(ovs, index=w.index)).sum() / w.sum() <= 0.5 + 1e-6
    assert (w <= 0.2 + 1e-9).all() and cash < 1e-9
    assert "overseas" in bound


def test_overseas_cap_impossible_is_reported():
    _, _, bound = _caps([0.1] * 10, list("abcdefghij"), [0.8] * 10)
    assert any("can't be met" in b for b in bound)


def test_lots():
    cfg = Config(capital=1_000_000, lot_size=100)
    lots = to_lots(pd.Series({"a": 0.5, "b": 0.5}), pd.Series({"a": 1234.0, "b": 6000.0}), cfg).set_index("code")
    assert lots.loc["a", "shares"] == 400 and lots.loc["b", "shares"] == 0 and lots.loc["b", "lot_too_big"]


# ---------------------------------------------------------------- Step 7

def test_correlation_in_worst_weeks():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2023-01-02", "2026-11-27")
    mkt = rng.normal(0, 0.01, len(days))
    a = mkt + rng.normal(0, 0.002, len(days))
    b = mkt + rng.normal(0, 0.002, len(days))
    c = rng.normal(0, 0.01, len(days))
    recs = []
    for code, r in {"13060": mkt, "A": a, "B": b, "C": c}.items():
        px = 100 * np.cumprod(1 + r)
        recs += [{"date": d, "code": code, "close": p} for d, p in zip(days, px)]
    rets = weekly_returns(pd.DataFrame(recs), "2026-11-27", 156)
    assert len(rets) == 156
    rep = correlation_report(rets, ["A", "B", "C"], Config()).set_index(["a", "b"])
    assert rep.loc[("A", "B"), "flag"] and rep.loc[("A", "B"), "corr_all"] > 0.9
    assert not rep.loc[("A", "C"), "flag"]
    assert rep.loc[("A", "B"), "worst_weeks"] == 16


# ---------------------------------------------------------------- fixes from the audit

def test_label_fallback_for_investment_securities_must_match_exactly():
    data = _csv([
        # IFRS: no 投資有価証券 balance, only cash-flow and P&L lines that contain the word
        ["jpigp_cor:PurchaseOfInvestmentSecuritiesInvCFIFRS", "投資有価証券の取得による支出",
         "CurrentYearDuration", "-5000"],
        ["jpigp_cor:GainOnSaleOfInvestmentSecuritiesIFRS", "投資有価証券売却益", "CurrentYearDuration", "300"],
    ])
    cur, _ = filing_years(facts_from_csv_zip(data), "2026-03-31")
    assert cur["investment_securities"] is None   # Phase 3 then falls back to 株式の保有状況
    data = _csv([
        ["jpcrp030000-asr_E1-000:OwnSecurities", "投資有価証券", "CurrentYearInstant", "7000"],
        ["jppfs_cor:PurchaseOfInvestmentSecuritiesInvCF", "投資有価証券の取得による支出",
         "CurrentYearDuration", "-5000"],
    ])
    cur, _ = filing_years(facts_from_csv_zip(data), "2026-03-31")
    assert cur["investment_securities"] == 7000


def _numbers(sheq, eq):
    from moat.phase3 import company_numbers
    annual = pd.DataFrame([{"fy_end": pd.Timestamp(f"{y}-03-31"), "Sales": 1e10, "OP": 1e9, "NP": 7e8,
                            "ShEq": sheq, "Eq": eq, "CashEq": 0.0, "CFO": 9e8} for y in (2025, 2026)])
    years = pd.DataFrame([{"fy_end": f"{y}-03-31", "cfo": 9e8, "capex_ppe": 2e8, "capex_intangible": None,
                           "da": 2e8, "debt": 0.0, "investment_securities": 0.0, "cross_holdings": None,
                           "net_income": 7e8, "dividends_paid": 2e8, "buybacks": 0.0} for y in (2025, 2026)])
    srow = pd.Series({"market_cap": 1e10, "sales_cagr": 0.05})
    return company_numbers(annual, {"years": years, "gov": {}}, srow, Config())


def test_unknown_equity_is_not_free_capital():
    assert math.isnan(_numbers(np.nan, np.nan)["op_roic_median"])      # was 100%
    assert math.isclose(_numbers(np.nan, 5e9)["op_roic_median"], 0.14)  # falls back to 純資産
    assert math.isclose(_numbers(7e9, 5e9)["op_roic_median"], 0.10)     # 株主資本 first




def test_feb_year_end_after_a_leap_year_is_one_year():
    newer = filing_years([], "2025-02-28")
    assert [r["fy_end"] for r in newer] == ["2025-02-28", "2024-02-29"]
    older = filing_years([], "2024-02-29")
    assert [r["fy_end"] for r in older] == ["2024-02-29", "2023-02-28"]
    merged = merge_filings([("2025-05-20", newer), ("2024-05-20", older)])
    assert merged["fy_end"].tolist() == ["2023-02-28", "2024-02-29", "2025-02-28"]
    assert filing_years([], "2025-03-20")[1]["fy_end"] == "2024-03-20"   # not a month-end: as is


def test_year_ends_a_day_apart_merge_into_one_year():
    # a 52/53-week year: the newer filing dates last year's end a day later
    rows = lambda end, v: [{"fy_end": end, "cfo": v, "debt": None}]  # noqa: E731
    merged = merge_filings([("2025-06-20", rows("2024-03-30", 2.0)), ("2024-06-20", rows("2024-03-29", 1.0))])
    assert len(merged) == 1 and merged.iloc[0]["fy_end"] == "2024-03-30" and merged.iloc[0]["cfo"] == 2.0
