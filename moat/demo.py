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
