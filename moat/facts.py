"""Numbers and governance facts from a 有報, for Phase 3.

A filing carries two fiscal years of statements (当期 and 前期), so a few
filings per company give a few years of history. Facts come from the EDINET
CSV (type=5) or, failing that, the inline XBRL (type=1).

Items are found by XBRL element name first (jppfs_cor for Japanese GAAP,
jpigp_cor ...IFRS for IFRS), then by Japanese label. Check the `found`
columns on the first real run, the same way Phase 2 checks its sections.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
import zipfile
from html.parser import HTMLParser

import pandas as pd

# item -> (element names, label keywords that must all appear)
ITEMS: dict[str, tuple[list[str], list[str]]] = {
    "cfo": (["NetCashProvidedByUsedInOperatingActivities",
             "NetCashProvidedByUsedInOperatingActivitiesIFRS"], ["営業活動によるキャッシュ・フロー"]),
    "capex_ppe": (["PurchaseOfPropertyPlantAndEquipmentInvCF",
                   "PurchaseOfPropertyPlantAndEquipmentInvCFIFRS"], ["有形固定資産の取得による支出"]),
    "capex_intangible": (["PurchaseOfIntangibleAssetsInvCF",
                          "PurchaseOfIntangibleAssetsInvCFIFRS"], ["無形固定資産の取得による支出"]),
    "da": (["DepreciationAndAmortizationOpeCF",
            "DepreciationAndAmortizationOpeCFIFRS"], ["減価償却費"]),
    "dividends_paid": (["CashDividendsPaidFinCF", "DividendsPaidFinCFIFRS"], ["配当金の支払額"]),
    "buybacks": (["PurchaseOfTreasuryStockFinCF", "PurchaseOfTreasurySharesFinCFIFRS"],
                 ["自己株式の取得による支出"]),
    "net_income": (["ProfitLossAttributableToOwnersOfParent",
                    "ProfitLossAttributableToOwnersOfParentIFRS"], ["親会社株主に帰属する当期純利益"]),
    "investment_securities": (["InvestmentSecurities"], ["投資有価証券"]),
}

# Items whose label fallback must match the whole label. 投資有価証券 is also part
# of 投資有価証券の取得による支出, 投資有価証券売却益 and more. IFRS filers have no
# such balance line at all, so they fall through to 株式の保有状況 in Phase 3.
EXACT_LABEL = {"investment_securities"}

# interest-bearing debt: every element found is added up
DEBT: list[tuple[str, str]] = [
    ("ShortTermLoansPayable", "短期借入金"),
    ("CommercialPapersLiabilities", "コマーシャル・ペーパー"),
    ("CurrentPortionOfBonds", "1年内償還予定の社債"),
    ("CurrentPortionOfLongTermLoansPayable", "1年内返済予定の長期借入金"),
    ("BondsPayable", "社債"),
    ("LongTermLoansPayable", "長期借入金"),
    ("BondsAndBorrowingsCLIFRS", ""),
    ("BondsAndBorrowingsNCLIFRS", ""),
    ("BorrowingsCLIFRS", ""),
    ("BorrowingsNCLIFRS", ""),
    ("BondsPayableNCLIFRS", ""),
]

# Contexts of the consolidated statements (or the only statements, for a
# company without subsidiaries). Anything with a member suffix is a note,
# a segment or a row of a table.
CURRENT = {"CurrentYearDuration", "CurrentYearInstant"}
PRIOR = {"Prior1YearDuration", "Prior1YearInstant"}
# 株式の保有状況 is reported for the company itself (提出会社)
HOLDING_CONTEXTS = {"CurrentYearInstant", "CurrentYearInstant_NonConsolidatedMember",
                    "FilingDateInstant"}


# ---------------------------------------------------------------- reading

def _decode(raw: bytes) -> str:
    for enc in ("utf-16", "utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def facts_from_csv_zip(data: bytes) -> list[dict]:
    out: list[dict] = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".csv") or "jpcrp" not in name.rsplit("/", 1)[-1]:
                continue
            rows = csv.reader(io.StringIO(_decode(z.read(name))), delimiter="\t")
            header = [h.strip().strip('"') for h in next(rows, [])]
            try:
                i_el, i_lab, i_ctx, i_val = (header.index(h) for h in ("要素ID", "項目名", "コンテキストID", "値"))
            except ValueError:
                continue
            for r in rows:
                if len(r) > max(i_el, i_lab, i_ctx, i_val):
                    out.append({"element": r[i_el].strip(), "label": r[i_lab].strip(),
                                "context": r[i_ctx].strip(), "value": r[i_val]})
    return out


class _Ix(HTMLParser):
    """ix:nonFraction (numbers) and ix:nonNumeric (text) facts."""

    BLOCK = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[dict] = []
        self.out: list[dict] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("ix:nonfraction", "ix:nonnumeric"):
            a = dict(attrs)
            self.stack.append({"tag": t, "element": a.get("name", ""), "context": a.get("contextref", ""),
                               "scale": a.get("scale", "0"), "sign": a.get("sign", ""), "chunks": []})
        elif t in self.BLOCK and self.stack:
            self.stack[-1]["chunks"].append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("ix:nonfraction", "ix:nonnumeric") and self.stack:
            f = self.stack.pop()
            text = "".join(f["chunks"])
            if f["tag"] == "ix:nonfraction":
                text = _ix_number(text, f["scale"], f["sign"])
            self.out.append({"element": f["element"], "label": "", "context": f["context"], "value": text})
            if self.stack:
                self.stack[-1]["chunks"].append("".join(f["chunks"]))
        elif t in self.BLOCK and self.stack:
            self.stack[-1]["chunks"].append("\n")

    def handle_data(self, data):
        if self.stack:
            self.stack[-1]["chunks"].append(data)


def _ix_number(text: str, scale: str, sign: str) -> str:
    t = unicodedata.normalize("NFKC", text).replace(",", "").strip()
    if t in ("", "-", "―", "－", "ー"):
        return "0"
    try:
        v = float(t) * 10 ** int(scale or 0)
    except ValueError:
        return ""
    return repr(-v if sign == "-" else v)


def facts_from_xbrl_zip(data: bytes) -> list[dict]:
    out: list[dict] = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in sorted(z.namelist()):
            low = name.lower()
            if "publicdoc" in low and (low.endswith(".htm") or low.endswith(".xhtml")):
                p = _Ix()
                p.feed(z.read(name).decode("utf-8", errors="replace"))
                out.extend(p.out)
    return out


# ---------------------------------------------------------------- picking

def _num(v) -> float | None:
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _local(element: str) -> str:
    return element.rsplit(":", 1)[-1]


def _pick(facts: list[dict], elements: list[str], keywords: list[str], contexts: set[str],
          exact: bool = False) -> float | None:
    """By element name; else a label equal to the keyword; else (unless exact)
    a label containing every keyword."""
    tests = [lambda f: _local(f["element"]) in elements]
    if keywords:
        if len(keywords) == 1:
            tests.append(lambda f: f["label"] == keywords[0])
        if not exact:
            tests.append(lambda f: all(k in f["label"] for k in keywords))
    for test in tests:
        for f in facts:
            if f["context"] in contexts and test(f):
                v = _num(f["value"])
                if v is not None:
                    return v
    return None


def _debt(facts: list[dict], contexts: set[str]) -> float | None:
    total, seen = 0.0, False
    for element, _label in DEBT:
        for f in facts:
            if f["context"] in contexts and _local(f["element"]) == element:
                v = _num(f["value"])
                if v is not None:
                    total += abs(v)
                    seen = True
                    break
    return total if seen else None


def _cross_holdings(facts: list[dict]) -> float | None:
    """Book value of 政策保有株式 (純投資目的以外の目的である投資株式), listed + unlisted."""
    vals: dict[str, float] = {}
    for f in facts:
        if f["context"] not in HOLDING_CONTEXTS:
            continue
        el = _local(f["element"])
        by_name = ("PurposesOtherThanPureInvestment" in el and "NumberOf" not in el
                   and ("AmountOnBalanceSheet" in el or "CarryingAmount" in el))
        by_label = "純投資目的以外" in f["label"] and "貸借対照表計上額" in f["label"] and "銘柄数" not in f["label"]
        if by_name or by_label:
            v = _num(f["value"])
            if v is not None:
                vals.setdefault(f["element"], v)
    return sum(vals.values()) if vals else None


_KANJI = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _kanji_to_int(s: str) -> int | None:
    if s.isdigit():
        return int(s)
    if s in _KANJI:
        return _KANJI[s]
    if len(s) == 2 and s[0] == "十" and s[1] in _KANJI:
        return 10 + _KANJI[s[1]]
    if len(s) == 2 and s[1] == "十" and s[0] in _KANJI:
        return _KANJI[s[0]] * 10
    return None


def governance(facts: list[dict]) -> dict:
    """Outside directors, total officers, parent company, read from the text."""
    text = unicodedata.normalize("NFKC", "\n".join(
        f["value"] for f in facts if len(f["value"]) > 20 and _num(f["value"]) is None))
    out = {"outside_directors": None, "officers": None, "has_parent": None}
    m = re.search(r"社外取締役(?:は|を)?\s*([0-9]+|[一二三四五六七八九十]{1,2})\s*名", text)
    if m:
        out["outside_directors"] = _kanji_to_int(m.group(1))
    m = re.search(r"男性\s*([0-9]+)\s*名\s*女性\s*([0-9]+)\s*名", text)
    if m:
        out["officers"] = int(m.group(1)) + int(m.group(2))
    if text:
        out["has_parent"] = bool(re.search(r"[(]\s*親会社\s*[)]", text))
    return out


def _prior_year_end(end: pd.Timestamp) -> pd.Timestamp:
    """One year back. A month-end stays a month-end: 2025-02-28 -> 2024-02-29."""
    prior = end - pd.DateOffset(years=1)
    return prior + pd.offsets.MonthEnd(0) if end.is_month_end else prior


def filing_years(facts: list[dict], period_end: str) -> list[dict]:
    """Two rows, 当期 and 前期, keyed by fiscal year end."""
    end = pd.Timestamp(period_end)
    rows = []
    for ctx_set, fy in ((CURRENT, end), (PRIOR, _prior_year_end(end))):
        row: dict = {"fy_end": fy.date().isoformat()}
        for item, (elements, keywords) in ITEMS.items():
            v = _pick(facts, elements, keywords, ctx_set, exact=item in EXACT_LABEL)
            if v is not None and item in ("capex_ppe", "capex_intangible", "da", "dividends_paid", "buybacks"):
                v = abs(v)
            row[item] = v
        row["debt"] = _debt(facts, ctx_set)
        rows.append(row)
    rows[0]["cross_holdings"] = _cross_holdings(facts)
    rows[1]["cross_holdings"] = None
    return rows


def merge_filings(per_filing: list[tuple[str, list[dict]]]) -> pd.DataFrame:
    """[(submitted, rows)] -> one row per fiscal year; the later filing wins, item by item.

    Years are matched by year and month, so a year end that two filings date a
    day or two apart (a 52/53-week year, say) is still one year.
    """
    frames = []
    for submitted, rows in per_filing:
        for r in rows:
            frames.append(dict(r, _submitted=submitted, _ym=str(r["fy_end"])[:7]))
    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(frames).sort_values(["_ym", "_submitted"])
    merged = df.groupby("_ym").agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else None)
    return merged.drop(columns="_submitted").reset_index(drop=True)
