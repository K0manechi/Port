import numpy as np
import pandas as pd

from moat.fundamentals import norm_code, parse_bars, parse_fins, parse_master, to_number


def test_blank_strings_become_nan():
    s = to_number(pd.Series(["100529000000", "", "-3.5"], dtype=object))
    assert s.iloc[0] == 100529000000.0
    assert np.isnan(s.iloc[1])
    assert s.iloc[2] == -3.5


def test_four_digit_codes_get_trailing_zero():
    assert norm_code("7203") == "72030"
    assert norm_code("72030") == "72030"
    assert norm_code(8697) == "86970"


def test_fins_record_shaped_like_the_v2_docs():
    rec = {"DiscDate": "2024-05-10", "DiscTime": "15:00:00", "Code": "86970", "DiscNo": "1",
           "DocType": "FYFinancialStatements_Consolidated_IFRS", "CurPerType": "FY",
           "CurFYSt": "2023-04-01", "CurFYEn": "2024-03-31",
           "Sales": "100529000000", "OP": "60000000000", "OdP": "", "NP": "40000000000",
           "TA": "", "NCTA": "900000000", "EqAR": "45.2", "CFO": "", "MatChgSub": "false"}
    f = parse_fins([rec])
    row = f.iloc[0]
    assert row["Sales"] == 100529000000.0
    assert np.isnan(row["OdP"])          # IFRS: no ordinary profit
    assert np.isnan(row["CFO"])
    assert row["TA"] == 900000000.0      # filled from the non-consolidated twin
    assert abs(row["EqAR"] - 0.452) < 1e-9  # percent stored as a fraction
    assert row["fy_end"] == pd.Timestamp("2024-03-31")


def test_master_and_bars():
    m = parse_master([{"Date": "2026-11-26", "Code": "86970", "CoName": "日本取引所グループ",
                       "CoNameEn": "Japan Exchange Group", "S33": "7200", "S33Nm": "その他金融業",
                       "Mkt": "0111", "MktNm": "プライム", "ScaleCat": "TOPIX Large70"}])
    assert m.loc[0, "market"] == "0111" and m.loc[0, "s33"] == "7200"
    b = parse_bars([{"Date": "2026-11-25", "Code": "8697", "C": "3000", "Va": "5000000000"}])
    assert b.loc[0, "code"] == "86970" and b.loc[0, "traded_value"] == 5e9
