"""Synthetic market shaped like J-Quants V2 records, with known answers.

Archetypes (codes 1xxx0 .. 7xxx0):
  moat        high, steady margins that rise after 2022; should PASS
  illiquid    a moat business nobody trades; dropped at the liquidity step
  cyclical    big swings and loss years
  squeezed    good business until 2022, then margins fall (no pricing power)
  levered     fine P&L, equity ratio around 20%
  bank        sector 7050; removed with the financials
  standard    a moat-like company on the Standard market; out of universe

It also plants the traps the point-in-time logic has to handle: forecast
revisions that look like FY rows, a restated year, a 9-month 変則決算, and
disclosures dated after the screen date.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

ASOF = "2026-11-26"
FY_ENDS = [dt.date(y, 3, 31) for y in range(2015, 2027)]  # FY2014 .. FY2025

ARCHETYPES = {
    # name: (count, first digit of code)
    "moat": (8, "1"), "illiquid": (2, "2"), "cyclical": (6, "3"), "squeezed": (6, "4"),
    "levered": (5, "5"), "bank": (3, "6"), "standard": (2, "7"),
}


def _s(x) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(int(round(x))) \
        if abs(x) >= 1 else f"{x:.4f}"


# Phase 3 numbers that only the 有報 carries, by archetype. Ratios are of net
# income (capex, dividends, buybacks) or of total assets (debt, securities).
_P3 = {
    "moat": dict(capex_da=1.1, debt=0.05, inv=0.05, xh=0.04, div=0.35, bb=0.15, ev_fcf=18),
    "cyclical": dict(capex_da=1.4, debt=0.30, inv=0.05, xh=0.04, div=0.30, bb=0.0, ev_fcf=10),
    "squeezed": dict(capex_da=1.2, debt=0.10, inv=0.05, xh=0.04, div=0.30, bb=0.0, ev_fcf=12),
    "levered": dict(capex_da=1.3, debt=0.60, inv=0.02, xh=0.01, div=0.30, bb=0.0, ev_fcf=12),
    "bank": dict(capex_da=1.0, debt=0.0, inv=0.05, xh=0.04, div=0.30, bb=0.0, ev_fcf=10),
}
_P3_CODE = {
    # moat-4: cheap, with a big cross-shareholding book (Step 4 should love it)
    "10040": dict(inv=0.30, xh=0.28, div=0.10, bb=0.0, mcap_sales=0.55),
    # moat-6: a real moat at an extreme price (Step 3 should reject it)
    "10060": dict(ev_fcf=60),
    # levered-1: equity ratio 20% but modest debt, like a railway (Step 2 lets it in)
    "50010": dict(debt=0.25),
}
# code -> list of yearly dicts, refreshed by every make_demo() call
TRUTH: dict[str, list[dict]] = {}


def _p3(kind: str, code: str) -> dict:
    base = _P3.get(kind if kind in _P3 else "moat")
    return dict(base, **_P3_CODE.get(code, {}))


def _company_years(kind: str, rng: np.random.Generator, p3: dict | None = None):
    p3 = p3 or _p3(kind, "")
    sales = rng.uniform(50e9, 500e9)
    rows = []
    for i, fy in enumerate(FY_ENDS):
        inflation = fy >= dt.date(2022, 4, 1)
        if kind in ("moat", "illiquid", "standard"):
            g, margin = 0.06, 0.22 + (0.02 if inflation else 0) + rng.normal(0, 0.01)
            eqar, fcf = 0.62, 0.95
        elif kind == "cyclical":
            g, margin = 0.02, 0.06 + 0.10 * np.sin(i * 1.3) + rng.normal(0, 0.02)
            eqar, fcf = 0.45, 0.5
        elif kind == "squeezed":
            g, margin = 0.03, (0.18 if not inflation else 0.13) + rng.normal(0, 0.005)
            eqar, fcf = 0.55, 0.85
        elif kind == "levered":
            g, margin = 0.04, 0.15 + rng.normal(0, 0.01)
            eqar, fcf = 0.20, 0.85
        else:  # bank
            g, margin = 0.01, 0.25 + rng.normal(0, 0.01)
            eqar, fcf = 0.05, 1.0
        sales *= 1 + g + rng.normal(0, 0.01)
        op = sales * margin
        np_ = op * 0.68
        ta = sales * (1.0 if kind != "bank" else 15.0)
        cash = ta * 0.15
        sheq = ta * eqar
        capex = np_ * 0.3
        rows.append(dict(fy=fy, Sales=sales, OP=op, NP=np_, TA=ta, CashEq=cash, ShEq=sheq,
                         Eq=sheq * 1.02, EqAR=eqar, CFO=np_ * (fcf + 0.3), CFI=-capex,
                         ShOutFY=1e8, TrShFY=2e6,
                         capex=capex, da=capex / p3["capex_da"], debt=ta * p3["debt"],
                         inv=ta * p3["inv"], xh=ta * p3["xh"], div=np_ * p3["div"],
                         bb=np_ * p3["bb"]))
    return rows


def _fins_record(code: str, row: dict, disc: dt.date, doc_type: str, start: dt.date | None = None,
                 per_type: str = "FY") -> dict:
    fy = row["fy"]
    start = start or dt.date(fy.year - 1, 4, 1)
    rec = {"DiscDate": disc.isoformat(), "DiscTime": "15:00:00", "Code": code,
           "DiscNo": f"{disc:%Y%m%d}{code}", "DocType": doc_type, "CurPerType": per_type,
           "CurPerSt": start.isoformat(), "CurPerEn": fy.isoformat(),
           "CurFYSt": start.isoformat(), "CurFYEn": fy.isoformat(), "OdP": "", "CFF": ""}
    for k in ["Sales", "OP", "NP", "TA", "CashEq", "ShEq", "Eq", "CFO", "CFI", "ShOutFY", "TrShFY"]:
        rec[k] = _s(row[k])
    rec["EqAR"] = f"{row['EqAR']:.3f}"
    return rec


def make_demo(seed: int = 7):
    rng = np.random.default_rng(seed)
    master, fins, bars = [], [], []
    kinds: dict[str, str] = {}
    for kind, (n, digit) in ARCHETYPES.items():
        for j in range(n):
            code = f"{digit}{j + 1:03d}0"
            kinds[code] = kind
            master.append({
                "Date": ASOF, "Code": code, "CoName": f"{kind}-{j + 1}",
                "CoNameEn": f"{kind.title()} Co {j + 1}", "S17": "", "S17Nm": "",
                "S33": "7050" if kind == "bank" else "3650",
                "S33Nm": "銀行業" if kind == "bank" else "電気機器",
                "ScaleCat": "TOPIX Mid400",
                "Mkt": "0112" if kind == "standard" else "0111",
                "MktNm": "スタンダード" if kind == "standard" else "プライム",
                "Mrgn": "2", "MrgnNm": "貸借", "ProdCat": "011"})
            p3 = _p3(kind, code)
            years = _company_years(kind, rng, p3)
            TRUTH[code] = years
            for row in years:
                disc = dt.date(row["fy"].year, 5, 12)
                fins.append(_fins_record(code, row, disc, "FYFinancialStatements_Consolidated_JP"))
                # forecast revision: FY period type, no actuals. Must be ignored.
                fins.append({"DiscDate": dt.date(row["fy"].year - 1, 11, 1).isoformat(), "Code": code,
                             "DocType": "EarnForecastRevision", "CurPerType": "FY",
                             "CurFYSt": dt.date(row["fy"].year - 1, 4, 1).isoformat(),
                             "CurFYEn": row["fy"].isoformat(), "Sales": "", "OP": "", "NP": ""})
            # bars: 60 trading days before ASOF, plus a few after it
            tv = 5e6 if kind == "illiquid" else rng.uniform(5e8, 5e9)
            close = rng.uniform(1000, 9000)
            # Phase 3: set the price from a target EV / FCF so the valuation
            # traps behave the same every run
            last = years[-1]
            shares = last["ShOutFY"] - last["TrShFY"]
            if "mcap_sales" in p3:
                mcap = p3["mcap_sales"] * last["Sales"]
            else:
                fcf0 = float(np.mean([y["CFO"] - y["capex"] for y in years[-3:]]))
                mcap = p3["ev_fcf"] * fcf0 + last["CashEq"] - last["debt"]
            close = mcap / shares
            day = dt.date.fromisoformat(ASOF)
            k = 0
            while k < 65:
                if day.weekday() < 5:
                    bars.append({"Date": day.isoformat(), "Code": code, "C": f"{close:.1f}",
                                 "Vo": "", "Va": f"{tv * rng.uniform(0.8, 1.2):.0f}"})
                    k += 1
                day -= dt.timedelta(days=1)

    # Trap 1: moat-1 restated FY2023. The later version must win.
    code = "10010"
    restated = [r for r in fins if r["Code"] == code and r["CurFYEn"] == "2024-03-31"
                and r["DocType"].startswith("FY")][0]
    fixed = dict(restated, DiscDate="2024-06-20", DiscNo="20240620" + code,
                 OP=str(int(float(restated["OP"]) * 1.01)))
    fins.append(fixed)

    # Trap 2: a 9-month irregular year for squeezed-1 (must be dropped).
    fins.append({"DiscDate": "2018-02-10", "Code": "40010", "DocType":
                 "FYFinancialStatements_Consolidated_JP", "CurPerType": "FY",
                 "CurFYSt": "2017-04-01", "CurFYEn": "2017-12-31", "Sales": "1", "OP": "-999999999999",
                 "NP": "-999999999999", "TA": "1", "CashEq": "0", "ShEq": "1", "EqAR": "0.01",
                 "CFO": "0", "CFI": "0"})

    return master, fins, bars, kinds


def after_asof_noise(seed: int = 11):
    """Disclosures and prices dated after ASOF, with absurd numbers.

    If any of this leaks into the screen, results change. tests use it.
    """
    rng = np.random.default_rng(seed)
    master, _, _, kinds = make_demo()
    fins, bars = [], []
    for m in master:
        code = m["Code"]
        # Out at 15:00 on the screen date itself: still not usable.
        fins.append({"DiscDate": ASOF, "Code": code,
                     "DocType": "FYFinancialStatements_Consolidated_JP", "CurPerType": "FY",
                     "CurFYSt": "2025-04-01", "CurFYEn": "2026-03-31",
                     "Sales": "7", "OP": "-7000000000000", "NP": "-7000000000000",
                     "TA": "3", "CashEq": "0", "ShEq": "1", "EqAR": "0.002",
                     "CFO": "-1", "CFI": "-1"})
        fins.append({"DiscDate": "2026-11-27", "Code": code,
                     "DocType": "FYFinancialStatements_Consolidated_JP", "CurPerType": "FY",
                     "CurFYSt": "2025-04-01", "CurFYEn": "2026-03-31",
                     "Sales": str(int(rng.uniform(1, 10))), "OP": "-1000000000000",
                     "NP": "-1000000000000", "TA": "5", "CashEq": "0", "ShEq": "1",
                     "EqAR": "0.001", "CFO": "-1", "CFI": "-1"})
        fins.append({"DiscDate": "2027-05-12", "Code": code,
                     "DocType": "FYFinancialStatements_Consolidated_JP", "CurPerType": "FY",
                     "CurFYSt": "2026-04-01", "CurFYEn": "2027-03-31",
                     "Sales": "1", "OP": "-1", "NP": "-1", "TA": "1", "CashEq": "0",
                     "ShEq": "1", "EqAR": "0.001", "CFO": "0", "CFI": "0"})
        for d in ["2026-11-27", "2026-11-30", "2026-12-01"]:
            bars.append({"Date": d, "Code": code, "C": "1.0", "Va": "1"})
    return fins, bars


# ================================================================ Phase 2 demo
#
# Synthetic 有報 text for the companies Phase 1 passes on, a fake EDINET that
# serves it, and a fake LLM whose answers include the failure modes the real
# one has: a made-up quote (moat-3) and two runs that disagree (moat-5).

import io as _io
import zipfile as _zipfile

from .yuho import SECTIONS as _SECTIONS

_TEXT = {
    "moat": {
        "business": "当社グループは、国内で唯一、特定医療機器向け精密部品の製造承認を取得しており、"
                    "主要顧客の生産ラインには当社装置が組み込まれております。",
        "policy": "原材料価格の上昇に対しては、販売価格の改定により転嫁を進め、利益率を維持いたしました。"
                  "当社部品は顧客製品の原価に占める割合が小さく、品質が重視されております。",
        "risks": "特定の原材料の調達先が限られているため、供給が途絶した場合には生産に影響を及ぼす可能性があります。"
                 "また、大規模な地震が発生した場合には事業に影響を及ぼす可能性があります。",
        "mdna": "保守サービス収入は、設置台数の増加に伴い前期比で増加いたしました。海外売上高比率は45%となりました。",
    },
    "levered": {
        "business": "当社は全国に物流拠点を展開し、地域の小売業者向けに商品を配送しております。",
        "policy": "借入金による拠点投資を継続し、配送網の効率化を図ってまいります。",
        "risks": "金利が上昇した場合には、支払利息の増加により業績に影響を及ぼす可能性があります。",
        "mdna": "売上高は既存顧客との取引拡大により増加いたしました。",
    },
    "squeezed": {
        "business": "当社は汎用電子部品を製造し、国内外の電機メーカーに販売しております。",
        "policy": "原材料価格の高騰を販売価格へ十分に転嫁できず、利益率が低下いたしました。",
        "risks": "海外メーカーとの価格競争が激化しており、販売価格が下落する可能性があります。",
        "mdna": "営業利益は原材料費の上昇により前期比で減少いたしました。",
    },
}


def demo_sections(kind: str) -> dict[str, str]:
    return dict(_TEXT.get(kind, _TEXT["levered"]))


def _csv_zip(sections: dict[str, str], numbers: list[tuple] | None = None,
             texts: list[tuple] | None = None) -> bytes:
    """EDINET-style CSV (type=5): UTF-16, tab separated, quoted."""
    header = ["要素ID", "項目名", "コンテキストID", "相対年度", "連結・個別", "期間・時点", "ユニットID", "単位", "値"]
    lines = ["\t".join(f'"{h}"' for h in header)]
    lines.append("\t".join(['"jpcrp_cor:NetSalesSummaryOfBusinessResults"', '"売上高"',
                            '"CurrentYearDuration"', '"当期"', '"連結"', '"期間"', '"JPY"', '"円"', '"1000"']))
    for key, text in sections.items():
        suffix, _, heading = _SECTIONS[key]
        lines.append("\t".join([f'"jpcrp_cor:{suffix}"', f'"{heading} [テキストブロック]"',
                                '"FilingDateInstant"', '"提出日時点"', '"その他"', '"時点"', '""', '""',
                                f'"{text}"']))
    for element, label, ctx, value in numbers or []:
        lines.append("\t".join([f'"{element}"', f'"{label}"', f'"{ctx}"', '"当期"', '"連結"', '"期間"',
                                '"JPY"', '"円"', f'"{int(round(value))}"']))
    for element, label, text in texts or []:
        lines.append("\t".join([f'"{element}"', f'"{label} [テキストブロック]"', '"FilingDateInstant"',
                                '"提出日時点"', '"その他"', '"時点"', '""', '""', f'"{text}"']))
    buf = _io.BytesIO()
    with _zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL_TO_CSV/jpcrp030000-asr-001_E99999-000_2026-03-31_01_2026-06-25.csv",
                   "\n".join(lines).encode("utf-16"))
    return buf.getvalue()


def _xbrl_zip(sections: dict[str, str], numbers: list[tuple] | None = None,
              texts: list[tuple] | None = None) -> bytes:
    """Inline XBRL (type=1). Numbers in millions of yen (scale 6), minus as sign="-"."""
    body = []
    for key, text in sections.items():
        suffix = _SECTIONS[key][0]
        body.append(f'<ix:nonNumeric name="jpcrp_cor:{suffix}" contextRef="FilingDateInstant" '
                    f'escape="true"><h3>{_SECTIONS[key][2]}</h3><p>{text}</p></ix:nonNumeric>')
    for element, _label, ctx, value in numbers or []:
        sign = ' sign="-"' if value < 0 else ""
        body.append(f'<p><ix:nonFraction name="{element}" contextRef="{ctx}" unitRef="JPY" '
                    f'decimals="-6" scale="6" format="ixt:num-dot-decimal"{sign}>'
                    f'{abs(value) / 1e6:,.0f}</ix:nonFraction></p>')
    for element, _label, text in texts or []:
        body.append(f'<ix:nonNumeric name="{element}" contextRef="FilingDateInstant"><p>{text}</p>'
                    "</ix:nonNumeric>")
    html = ('<?xml version="1.0" encoding="utf-8"?><html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">'
            "<body>" + "".join(body) + "</body></html>")
    buf = _io.BytesIO()
    with _zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL/PublicDoc/0101010_honbun_jpcrp030000-asr-001_E99999-000_2026-03-31_01_2026-06-25_ixbrl.htm",
                   html.encode("utf-8"))
    return buf.getvalue()


def _numbers(code: str, year: int) -> list[tuple]:
    """Phase 3 facts for the 有報 covering the fiscal year ending March `year`."""
    rows = {r["fy"].year: r for r in TRUTH.get(code, [])}
    out: list[tuple] = []
    for ctx_d, ctx_i, y in (("CurrentYearDuration", "CurrentYearInstant", year),
                            ("Prior1YearDuration", "Prior1YearInstant", year - 1)):
        r = rows.get(y)
        if r is None:
            continue
        out += [
            ("jppfs_cor:NetCashProvidedByUsedInOperatingActivities", "営業活動によるキャッシュ・フロー", ctx_d, r["CFO"]),
            ("jppfs_cor:PurchaseOfPropertyPlantAndEquipmentInvCF", "有形固定資産の取得による支出", ctx_d, -0.8 * r["capex"]),
            ("jppfs_cor:PurchaseOfIntangibleAssetsInvCF", "無形固定資産の取得による支出", ctx_d, -0.2 * r["capex"]),
            ("jppfs_cor:DepreciationAndAmortizationOpeCF", "減価償却費、営業活動によるキャッシュ・フロー", ctx_d, r["da"]),
            ("jppfs_cor:CashDividendsPaidFinCF", "配当金の支払額", ctx_d, -r["div"]),
            ("jppfs_cor:ProfitLossAttributableToOwnersOfParent", "親会社株主に帰属する当期純利益", ctx_d, r["NP"]),
            ("jppfs_cor:InvestmentSecurities", "投資有価証券", ctx_i, r["inv"]),
        ]
        if r["bb"]:
            out.append(("jppfs_cor:PurchaseOfTreasuryStockFinCF", "自己株式の取得による支出", ctx_d, -r["bb"]))
        if r["debt"]:  # a debt-free company simply has no borrowing lines
            out += [("jppfs_cor:ShortTermLoansPayable", "短期借入金", ctx_i, 0.3 * r["debt"]),
                    ("jppfs_cor:LongTermLoansPayable", "長期借入金", ctx_i, 0.7 * r["debt"])]
    cur = rows.get(year)
    if cur is not None:
        # a segment note with the same element: must not be read as the balance sheet
        out.append(("jppfs_cor:LongTermLoansPayable", "長期借入金",
                    "CurrentYearInstant_ReportableSegmentsMember", 9e15))
        # 株式の保有状況 (提出会社): found by label; the issue count must be ignored
        lab = "純投資目的以外の目的である投資株式 貸借対照表計上額の合計額"
        ctx = "CurrentYearInstant_NonConsolidatedMember"
        out += [(f"jpcrp030000-asr_E{code}-000:CrossHoldingsListed", f"{lab}（非上場株式以外の株式）", ctx, 0.9 * cur["xh"]),
                (f"jpcrp030000-asr_E{code}-000:CrossHoldingsUnlisted", f"{lab}（非上場株式）", ctx, 0.1 * cur["xh"]),
                (f"jpcrp030000-asr_E{code}-000:CrossHoldingsCount", "純投資目的以外の目的である投資株式 銘柄数", ctx, 25)]
    return out


def _governance_text(code: str) -> list[tuple]:
    if code == "10040":  # moat-4: few outside directors, listed parent
        officers = "役員一覧 男性9名 女性1名 (役員のうち女性の比率10.0%) 当社の社外取締役は1名、社外監査役は2名であります。"
        affiliates = "(親会社) サンプルホールディングス株式会社 東京都千代田区 議決権の被所有割合 52.0%"
    else:
        officers = "役員一覧 男性8名 女性2名 (役員のうち女性の比率20.0%) 当社の社外取締役は4名、社外監査役は2名であります。"
        affiliates = "(連結子会社) サンプル販売株式会社 大阪府大阪市 議決権の所有割合 100.0%"
    return [("jpcrp_cor:InformationAboutOfficersTextBlock", "役員の状況", officers),
            ("jpcrp_cor:OverviewOfAffiliatedEntitiesTextBlock", "関係会社の状況", affiliates)]


class FakeEdinet:
    """Serves daily lists and documents like EDINET API v2 would."""

    def __init__(self, lists: dict[str, list[dict]], docs: dict[tuple[str, int], bytes]):
        self.lists, self.docs = lists, docs
        self.doc_calls: list[tuple[str, int]] = []

    def documents(self, date: str) -> list[dict]:
        return self.lists.get(date, [])

    def document(self, doc_id: str, kind: int) -> bytes:
        self.doc_calls.append((doc_id, kind))
        return self.docs[(doc_id, kind)]


def make_edinet_demo(kinds: dict[str, str]) -> FakeEdinet:
    """Four 有報 per company (FY2022 to FY2025), with the traps the filing index
    has to handle. Call make_demo() first: the numbers come from TRUTH."""
    lists: dict[str, list[dict]] = {}
    docs: dict[tuple[str, int], bytes] = {}

    def add(date, code, doc_id, period_end, *, csv=True, withdrawn=False, doc_type="120"):
        lists.setdefault(date, []).append({
            "seqNumber": len(lists.get(date, [])) + 1, "docID": doc_id, "edinetCode": "E99999",
            "secCode": code, "filerName": f"filer {code}", "docTypeCode": doc_type,
            "periodStart": None, "periodEnd": period_end, "submitDateTime": f"{date} 15:00",
            "withdrawalStatus": "1" if withdrawn else "0", "xbrlFlag": "1",
            "csvFlag": "1" if csv else "0", "pdfFlag": "1"})

    for code, kind in kinds.items():
        if kind not in ("moat", "levered", "squeezed") or code == "10080":
            continue  # moat-8 has no 有報 in the window: shows up as no_filing
        doc = f"S100{code[:4]}"
        sec = demo_sections(kind)
        gov = _governance_text(code)
        csv = code != "10020"  # moat-2's latest has no CSV: exercises the XBRL path
        add("2026-06-25", code, doc, "2026-03-31", csv=csv)
        docs[(doc, 5)] = _csv_zip(sec, _numbers(code, 2026), gov)
        docs[(doc, 1)] = _xbrl_zip(sec, _numbers(code, 2026), gov)
        # earlier 有報: only Phase 3 looks back this far
        for year, day in ((2025, "2025-06-26"), (2024, "2024-06-26"), (2023, "2023-06-28")):
            old = f"{doc}Y{year}"
            add(day, code, old, f"{year}-03-31")
            docs[(old, 5)] = _csv_zip(sec, _numbers(code, year), gov)
    # moat-7: a withdrawn filing and one filed after the screen date, both ignored.
    # The late one carries absurd numbers, so a leak would show.
    add("2026-09-01", "10070", "S100WDRN", "2026-03-31", withdrawn=True)
    add("2026-11-27", "10070", "S100LATE", "2026-03-31")
    absurd = [(e, lab, c, v * -1000) for e, lab, c, v in _numbers("10070", 2026)]
    docs[("S100LATE", 5)] = _csv_zip(demo_sections("moat"), absurd, _governance_text("10040"))
    docs[("S100WDRN", 5)] = docs[("S100LATE", 5)]
    # a quarterly report (docTypeCode 140) for moat-1: not a 有報
    add("2026-08-10", "10010", "S100QTR1", "2026-06-30", doc_type="140")
    return FakeEdinet(lists, docs)


# Hand-fixed buckets for the demo (what buckets.csv would hold). Three names
# share "medical licence", so the 2-name bucket cap has to drop one.
DEMO_BUCKETS = {"10010": "medical licence", "10040": "medical licence", "10070": "medical licence",
                "10020": "installed base", "10030": "installed base", "10060": "installed base"}


def demo_prices(codes: list[str], buckets: dict[str, str], market: str = "13060",
                start: str = "2023-06-01", end: str = "2026-12-31", seed: int = 3) -> list[dict]:
    """Daily adjusted closes from a market + bucket + own-noise model, so names
    in the same bucket move together. Runs past ASOF on purpose."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    mkt = rng.normal(0.0003, 0.010, len(days))
    factors = {b: rng.normal(0, 0.012, len(days)) for b in sorted(set(buckets.values()))}
    out = []
    series = {market: mkt}
    for c in codes:
        f = factors.get(buckets.get(c, ""), np.zeros(len(days)))
        series[c] = mkt + f + rng.normal(0, 0.006, len(days))
    for c, r in series.items():
        px = 1000 * np.cumprod(1 + r)
        out += [{"Date": d.date().isoformat(), "Code": c, "C": f"{p:.2f}", "AdjC": f"{p:.2f}"}
                for d, p in zip(days, px)]
    return out


def _score(score, quote, reason="demo"):
    return {"score": score, "reason": reason, "quote": quote if score else ""}


def fake_answer(kinds: dict[str, str]):
    """LLM stand-in. Quotes are copied from _TEXT, except where noted."""
    m, lv, sq = _TEXT["moat"], _TEXT["levered"], _TEXT["squeezed"]

    def answer(code: str, run: int) -> dict:
        kind = kinds.get(code, "levered")
        if kind == "moat":
            pricing = _score(2, "販売価格の改定により転嫁を進め、利益率を維持いたしました")
            barriers = _score(2, "国内で唯一、特定医療機器向け精密部品の製造承認を取得")
            if code == "10030":  # made-up quote: verification must zero it
                pricing = _score(2, "当社は毎年すべての製品価格を10%引き上げております")
            if code == "10050" and run == 2:  # the two runs disagree
                barriers = _score(0, "")
            return {
                "moats": [
                    {"type": "regulation_or_license", "claim": "only licensed maker in Japan",
                     "quote": "国内で唯一、特定医療機器向け精密部品の製造承認を取得しており", "section": "business"},
                    {"type": "installed_base", "claim": "equipment built into customer lines",
                     "quote": "主要顧客の生産ラインには当社装置が組み込まれております", "section": "business"},
                ],
                "scores": {"barriers_to_entry": barriers, "pricing_power": pricing,
                           "runway": _score(1, "保守サービス収入は、設置台数の増加に伴い前期比で増加"),
                           "disruption_safety": _score(1, "特定の原材料の調達先が限られているため")},
                "red_flags": [{"flag": "single-source raw material",
                               "quote": "特定の原材料の調達先が限られているため、供給が途絶した場合"}],
                "overseas_sales": {"stated": True, "share_pct": 45, "quote": "海外売上高比率は45%となりました"},
                "thesis": "Sole licensed maker whose parts sit inside customers' production lines.",
            }
        if kind == "squeezed":
            return {
                "moats": [],
                "scores": {"barriers_to_entry": _score(1, "国内外の電機メーカーに販売しております"),
                           "pricing_power": _score(0, ""),
                           "runway": _score(1, "汎用電子部品を製造し、国内外の電機メーカーに販売"),
                           "disruption_safety": _score(0, "")},
                "red_flags": [{"flag": "price competition from overseas makers",
                               "quote": "海外メーカーとの価格競争が激化しており"},
                              {"flag": "could not pass on costs", "quote": "販売価格へ十分に転嫁できず"}],
                "overseas_sales": {"stated": False, "share_pct": 0, "quote": ""},
                "thesis": "Commodity components maker without pricing power.",
            }
        return {  # levered
            "moats": [{"type": "scale_cost", "claim": "nationwide depot network",
                       "quote": "全国に物流拠点を展開し", "section": "business"}],
            "scores": {"barriers_to_entry": _score(1, "当社は全国に物流拠点を展開し"),
                       "pricing_power": _score(1, "既存顧客との取引拡大により増加"),
                       "runway": _score(1, "既存顧客との取引拡大により増加いたしました"),
                       "disruption_safety": _score(1, "支払利息の増加により業績に影響")},
            "red_flags": [{"flag": "interest-rate sensitive", "quote": "金利が上昇した場合には、支払利息の増加"}],
            "overseas_sales": {"stated": False, "share_pct": 0, "quote": ""},
            "thesis": "Regional distributor with scale but debt.",
        }

    return answer


# ================================================================ Backtest demo
#
# Daily bars from March 2020 for every demo company and the TOPIX ETF, so the
# Phase 1 screen can be re-run every June from 2020. Moat names drift up,
# squeezed names turn down once costs rise in 2022, cyclicals swing. Two
# events the backtest has to handle: moat-8 is bought out and delisted in
# April 2024, and moat-2 splits 2-for-1 in October 2023 (C halves, AdjC doesn't).

BT_START = "2020-03-02"
DELISTED = {"10080": "2024-04-26"}          # last trading day
SPLITS = {"10020": ("2023-10-02", 2.0)}     # first day at the new share count
_DRIFT = {  # kind: (beta, yearly alpha, yearly own volatility)
    "moat": (0.8, 0.05, 0.18), "illiquid": (0.8, 0.05, 0.18), "standard": (0.8, 0.05, 0.18),
    "cyclical": (1.4, -0.02, 0.30), "squeezed": (1.0, 0.01, 0.22), "levered": (1.1, 0.0, 0.20),
    "bank": (1.0, 0.0, 0.18)}


def demo_backtest_bars(kinds: dict[str, str], market: str = "13060", seed: int = 5) -> list[dict]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(BT_START, ASOF)
    n = len(days)
    mkt = rng.normal(0.06 / 252, 0.16 / np.sqrt(252), n)
    bear = (days >= "2022-01-01") & (days < "2022-07-01")   # a 25% fall for the drawdown checks
    mkt[bear] -= 0.25 / bear.sum()
    series = {market: (mkt, 5e10)}
    for code, kind in kinds.items():
        beta, alpha, vol = _DRIFT[kind]
        a = np.full(n, alpha / 252)
        if kind == "squeezed":
            a[days >= "2022-04-01"] = -0.10 / 252
        r = beta * mkt + a + rng.normal(0, vol / np.sqrt(252), n)
        if code in DELISTED:  # tender offer at a 35% premium, then flat until delisting
            ann = days.get_indexer([pd.Timestamp("2024-02-14")])[0]
            r[ann] = 0.35
            r[ann + 1:] = rng.normal(0, 0.0005, n - ann - 1)
        tv = 5e6 if kind == "illiquid" else rng.uniform(5e8, 5e9)
        series[code] = (r, tv)
    out = []
    for code, (r, tv) in series.items():
        adj = 1000 * np.cumprod(1 + r)
        last = pd.Timestamp(DELISTED.get(code, ASOF))
        split_day, ratio = SPLITS.get(code, (None, 1.0))
        for d, p in zip(days, adj):
            if d > last:
                break
            raw = p * ratio if split_day and d < pd.Timestamp(split_day) else p
            out.append({"Date": d.date().isoformat(), "Code": code, "C": f"{raw:.2f}", "AdjC": f"{p:.2f}",
                        "Va": f"{tv * rng.uniform(0.8, 1.2):.0f}"})
    return out


def demo_history(cfg):
    """The backtest History for the synthetic market (see moat.backtest)."""
    master, fins, _, kinds = make_demo()
    return history_from_records(master, fins, demo_backtest_bars(kinds), cfg)


def history_from_records(master: list[dict], fins: list[dict], bars: list[dict], cfg):
    """A History from raw J-Quants-shaped records: month-end closes from the daily bars."""
    from .backtest import build_history
    from .fundamentals import parse_bars, parse_fins, parse_master, parse_prices

    m = parse_master(master)
    daily = parse_bars(bars)
    px = parse_prices(bars)
    month_end = px.groupby(px["date"].dt.to_period("M"))["date"].transform("max")
    px = px[(px["date"] == month_end) & (px["date"] >= pd.Timestamp("2020-06-01"))]
    prices = px.pivot(index="date", columns="code", values="close").sort_index()

    def master_at(day):
        gone = {c for c, d in DELISTED.items() if pd.Timestamp(d) < day}
        return m[~m["code"].isin(gone)].reset_index(drop=True)

    def bars_before(day):
        return daily[(daily["date"] < day) & (daily["date"] >= day - pd.Timedelta(days=120))]

    return build_history(prices, master_at, bars_before, parse_fins(fins), cfg)
