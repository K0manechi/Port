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


def _company_years(kind: str, rng: np.random.Generator):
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
            g, margin = 0.03, (0.16 if not inflation else 0.09) + rng.normal(0, 0.005)
            eqar, fcf = 0.55, 0.85
        elif kind == "levered":
            g, margin = 0.04, 0.15 + rng.normal(0, 0.01)
            eqar, fcf = 0.20, 0.8
        else:  # bank
            g, margin = 0.01, 0.25 + rng.normal(0, 0.01)
            eqar, fcf = 0.05, 1.0
        sales *= 1 + g + rng.normal(0, 0.01)
        op = sales * margin
        np_ = op * 0.68
        ta = sales * (1.0 if kind != "bank" else 15.0)
        cash = ta * 0.15
        sheq = ta * eqar
        rows.append(dict(fy=fy, Sales=sales, OP=op, NP=np_, TA=ta, CashEq=cash, ShEq=sheq,
                         Eq=sheq * 1.02, EqAR=eqar, CFO=np_ * (fcf + 0.3), CFI=-np_ * 0.3,
                         ShOutFY=1e8, TrShFY=2e6))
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
            years = _company_years(kind, rng)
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


def _csv_zip(sections: dict[str, str]) -> bytes:
    header = ["要素ID", "項目名", "コンテキストID", "相対年度", "連結・個別", "期間・時点", "ユニットID", "単位", "値"]
    lines = ["\t".join(f'"{h}"' for h in header)]
    lines.append("\t".join(['"jpcrp_cor:NetSalesSummaryOfBusinessResults"', '"売上高"',
                            '"CurrentYearDuration"', '"当期"', '"連結"', '"期間"', '"JPY"', '"円"', '"1000"']))
    for key, text in sections.items():
        suffix, _, heading = _SECTIONS[key]
        lines.append("\t".join([f'"jpcrp_cor:{suffix}"', f'"{heading} [テキストブロック]"',
                                '"FilingDateInstant"', '"提出日時点"', '"その他"', '"時点"', '""', '""',
                                f'"{text}"']))
    buf = _io.BytesIO()
    with _zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL_TO_CSV/jpcrp030000-asr-001_E99999-000_2026-03-31_01_2026-06-25.csv",
                   "\n".join(lines).encode("utf-16"))
    return buf.getvalue()


def _xbrl_zip(sections: dict[str, str]) -> bytes:
    body = []
    for key, text in sections.items():
        suffix = _SECTIONS[key][0]
        body.append(f'<ix:nonNumeric name="jpcrp_cor:{suffix}" contextRef="FilingDateInstant" '
                    f'escape="true"><h3>{_SECTIONS[key][2]}</h3><p>{text}</p></ix:nonNumeric>')
    html = ('<?xml version="1.0" encoding="utf-8"?><html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">'
            "<body>" + "".join(body) + "</body></html>")
    buf = _io.BytesIO()
    with _zipfile.ZipFile(buf, "w") as z:
        z.writestr("XBRL/PublicDoc/0101010_honbun_jpcrp030000-asr-001_E99999-000_2026-03-31_01_2026-06-25_ixbrl.htm",
                   html.encode("utf-8"))
    return buf.getvalue()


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
    """One 有報 per company, with the traps the filing index has to handle."""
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
        csv = code != "10020"  # moat-2 has no CSV: exercises the XBRL path
        add("2026-06-25", code, doc, "2026-03-31", csv=csv)
        docs[(doc, 5)] = _csv_zip(sec)
        docs[(doc, 1)] = _xbrl_zip(sec)
        # last year's 有報: older, must lose to this year's
        add("2025-06-26", code, doc + "OLD", "2025-03-31")
        docs[(doc + "OLD", 5)] = _csv_zip({"business": "古い有報です。"})
    # moat-7: a withdrawn filing and one filed after the screen date, both ignored
    add("2026-09-01", "10070", "S100WDRN", "2026-03-31", withdrawn=True)
    add("2026-11-27", "10070", "S100LATE", "2026-03-31")
    # a quarterly report (docTypeCode 140) for moat-1: not a 有報
    add("2026-08-10", "10010", "S100QTR1", "2026-06-30", doc_type="140")
    return FakeEdinet(lists, docs)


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
