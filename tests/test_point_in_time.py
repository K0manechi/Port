import pandas as pd

from moat.config import Config
from moat.demo import ASOF, after_asof_noise, make_demo
from moat.fundamentals import annual_reports, parse_bars, parse_fins, parse_master
from moat.screen import run_screen


def _fy(code, fy_end, disc, sales="100", op="10", doc="FYFinancialStatements_Consolidated_JP",
        start=None):
    start = start or f"{int(fy_end[:4]) - 1}-04-01"
    return {"DiscDate": disc, "Code": code, "DocType": doc, "CurPerType": "FY",
            "CurFYSt": start, "CurFYEn": fy_end, "Sales": sales, "OP": op, "NP": "7"}


def test_only_disclosures_strictly_before_asof():
    f = parse_fins([_fy("10010", "2025-03-31", "2025-05-12"),
                    _fy("10010", "2026-03-31", "2026-05-12")])
    assert len(annual_reports(f, "2026-05-12")) == 1   # same day: not yet usable
    assert len(annual_reports(f, "2026-05-13")) == 2


def test_latest_restatement_before_asof_wins():
    f = parse_fins([_fy("10010", "2025-03-31", "2025-05-12", op="10"),
                    _fy("10010", "2025-03-31", "2025-07-01", op="12"),
                    _fy("10010", "2025-03-31", "2026-01-10", op="99")])
    a = annual_reports(f, "2025-12-31")
    assert len(a) == 1 and a.iloc[0]["OP"] == 12


def test_forecast_revisions_and_irregular_years_are_ignored():
    f = parse_fins([_fy("10010", "2025-03-31", "2024-11-01", sales="", doc="EarnForecastRevision"),
                    _fy("10010", "2017-12-31", "2018-02-10", start="2017-04-01"),  # 9 months
                    _fy("10010", "2025-03-31", "2025-05-12")])
    a = annual_reports(f, "2026-01-01")
    assert a["fy_end"].tolist() == [pd.Timestamp("2025-03-31")]


def test_scrambling_everything_after_asof_changes_nothing():
    master, fins, bars, _ = make_demo()
    noise_fins, noise_bars = after_asof_noise()
    cfg = Config()
    clean, f1 = run_screen(parse_master(master), parse_fins(fins), parse_bars(bars), ASOF, cfg)
    dirty, f2 = run_screen(parse_master(master), parse_fins(fins + noise_fins),
                           parse_bars(bars + noise_bars), ASOF, cfg)
    assert f1 == f2
    pd.testing.assert_frame_equal(clean, dirty)


def test_the_noise_would_matter_if_it_leaked():
    """Guards the test above: the noise must be strong enough to change results."""
    master, fins, bars, _ = make_demo()
    noise_fins, noise_bars = after_asof_noise()
    cfg = Config()
    later = "2027-06-01"
    clean, _ = run_screen(parse_master(master), parse_fins(fins), parse_bars(bars), later, cfg)
    dirty, _ = run_screen(parse_master(master), parse_fins(fins + noise_fins),
                          parse_bars(bars + noise_bars), later, cfg)
    assert (clean["status"] == "pass").sum() > 0
    assert (dirty["status"] == "pass").sum() == 0
