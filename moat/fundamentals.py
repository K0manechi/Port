"""Turn raw J-Quants records into clean, point-in-time tables.

The one rule that matters: a figure can only be used if it was disclosed
before the screen date. `annual_reports(..., asof)` enforces that, and
tests/test_no_lookahead.py checks it by scrambling everything after asof.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["Sales", "OP", "OdP", "NP", "EPS", "TA", "Eq", "EqAR", "ShEq", "BPS",
           "CFO", "CFI", "CFF", "CashEq", "ShOutFY", "TrShFY", "AvgSh"]

# Non-consolidated twins, used only when the consolidated field is blank.
NC_FALLBACK = {"Sales": "NCSales", "OP": "NCOP", "NP": "NCNP", "TA": "NCTA",
               "Eq": "NCEq", "EqAR": "NCEqAR", "ShEq": "NCShEq"}


def to_number(series: pd.Series) -> pd.Series:
    """J-Quants sends numbers as strings and blanks as "". Both -> float/NaN."""
    return pd.to_numeric(series.replace("", np.nan), errors="coerce").astype(float)


def norm_code(code) -> str:
    """4-digit codes get the trailing 0 that J-Quants uses (7203 -> 72030)."""
    s = str(code).strip()
    return s + "0" if len(s) == 4 else s


# ---------------------------------------------------------------- master

def parse_master(records: list[dict]) -> pd.DataFrame:
    cols = {"Code": "code", "CoName": "name", "CoNameEn": "name_en", "S33": "s33",
            "S33Nm": "s33_name", "Mkt": "market", "MktNm": "market_name",
            "ScaleCat": "scale_cat"}
    df = pd.DataFrame(records)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[list(cols)].rename(columns=cols)
    for c in df.columns:
        df[c] = df[c].astype(str)
    df["code"] = df["code"].map(norm_code)
    return df.drop_duplicates("code").reset_index(drop=True)


# ---------------------------------------------------------------- prices

def parse_bars(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "close", "traded_value"])
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"]),
        "code": df["Code"].astype(str).map(norm_code),
        "close": to_number(df["C"].astype(object)) if "C" in df else np.nan,
        "traded_value": to_number(df["Va"].astype(object)) if "Va" in df else np.nan,
    })
    return out


def parse_prices(records: list[dict]) -> pd.DataFrame:
    """Daily closes for returns: the adjusted close (AdjC) where J-Quants gives one."""
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "close"])
    col = "AdjC" if "AdjC" in df.columns else "C"
    return pd.DataFrame({"date": pd.to_datetime(df["Date"]),
                         "code": df["Code"].astype(str).map(norm_code),
                         "close": to_number(df[col].astype(object))})


def parse_closes(records: list[dict]) -> pd.DataFrame:
    """Daily close (what you trade at) and adjusted close (what returns are measured on).

    AdjC comes back on today's share basis, so after a split the past adjusted
    closes change. Use both columns from the same download, never mix downloads.
    """
    df = pd.DataFrame(records)
    if df.empty or "C" not in df.columns:
        return pd.DataFrame(columns=["date", "code", "close", "adj"])
    close = to_number(df["C"].astype(object))
    adj = to_number(df["AdjC"].astype(object)) if "AdjC" in df.columns else close
    out = pd.DataFrame({"date": pd.to_datetime(df["Date"]),
                        "code": df["Code"].astype(str).map(norm_code),
                        "close": close, "adj": adj.fillna(close)})
    return out.dropna(subset=["close"]).reset_index(drop=True)


# ---------------------------------------------------------------- fins

def parse_fins(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df = df.copy()
    for c in ["DiscDate", "CurFYSt", "CurFYEn", "CurPerType", "DocType", "Code"]:
        if c not in df.columns:
            df[c] = ""
    df["Code"] = df["Code"].astype(str).map(norm_code)
    for c in NUMERIC + list(NC_FALLBACK.values()):
        if c in df.columns:
            df[c] = to_number(df[c].astype(object))
        else:
            df[c] = np.nan
    for c, nc in NC_FALLBACK.items():
        df[c] = df[c].fillna(df[nc])
    # EqAR: accept 0.45 or 45 and store as a fraction
    df.loc[df["EqAR"] > 1.5, "EqAR"] = df.loc[df["EqAR"] > 1.5, "EqAR"] / 100.0
    df["disc_date"] = pd.to_datetime(df["DiscDate"].replace("", np.nan), errors="coerce")
    df["fy_start"] = pd.to_datetime(df["CurFYSt"].replace("", np.nan), errors="coerce")
    df["fy_end"] = pd.to_datetime(df["CurFYEn"].replace("", np.nan), errors="coerce")
    return df


def annual_reports(fins: pd.DataFrame, asof: str | pd.Timestamp) -> pd.DataFrame:
    """One row per (company, fiscal year), using only what was public before asof.

    - Keeps full-year results (CurPerType FY, DocType starting FYFinancialStatements).
      Forecast revisions also carry CurPerType FY, so the DocType check matters.
    - Uses disclosures dated strictly before asof (a 決算短信 out at 15:00 on
      the screen date is not usable that day).
    - If a year was restated or corrected, the latest version before asof wins.
    - Drops irregular years (変則決算) that aren't roughly 12 months long.
    """
    if fins.empty:
        return fins
    asof = pd.Timestamp(asof)
    f = fins[(fins["CurPerType"].astype(str) == "FY")
             & fins["DocType"].astype(str).str.startswith("FYFinancialStatements")
             & (fins["disc_date"] < asof)
             & fins["fy_end"].notna()
             & fins["Sales"].notna()].copy()
    length = (f["fy_end"] - f["fy_start"]).dt.days
    f = f[length.isna() | length.between(330, 400)]
    order = ["Code", "fy_end", "disc_date"] + (["DiscNo"] if "DiscNo" in f.columns else [])
    f = f.sort_values(order)
    f = f.drop_duplicates(["Code", "fy_end"], keep="last")
    return f.reset_index(drop=True)
