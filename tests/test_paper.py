import dataclasses

import pandas as pd
import pytest

from moat.__main__ import main
from moat.config import Config
from moat.fundamentals import parse_closes
from moat.paper import (Panel, PaperError, append_ledger, build_report, check_previous_used,
                        check_review, fill_date, holding_codes, load_ledger, rebalance, review_book,
                        scorecard, sell_notes, shares_held, start_book, value_series)

MKT = "13060"
DAYS = ["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]


def _px(table: dict[str, list], days=DAYS) -> pd.DataFrame:
    """{code: [close, ...]} or {code: [(close, adj), ...]} -> parsed closes."""
    recs = []
    for code, vals in table.items():
        for d, v in zip(days, vals):
            if v is None:
                continue
            c, a = v if isinstance(v, tuple) else (v, v)
            recs.append({"Date": d, "Code": code, "C": str(c), "AdjC": str(a)})
    return parse_closes(recs)


def _target(weights: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"code": list(weights), "name": [f"n{c}" for c in weights],
                         "target_weight": list(weights.values())})


@pytest.fixture
def cfg(tmp_path):
    return Config(paper_dir=str(tmp_path / "paper"), out_dir=str(tmp_path / "out"))


def test_start_fills_at_first_close_after_asof(cfg):
    # absurd prices on the review date itself: they must not be used
    p = Panel(_px({MKT: [100] * 6, "10010": [1000, 1, 1000, 1000, 1000, 1000],
                   "10020": [2000, 1, 2000, 2000, 2000, 2000]}))
    led = start_book(_target({"10010": 0.5, "10020": 0.3}), p, "2026-11-26", 1_000_000, cfg)
    assert set(led["trade_date"]) == {"2026-11-27"}
    buys = led[led["side"] == "buy"].set_index("code")
    assert buys.loc["10010", "shares"] == 500           # 50% of 1m at 1,000, in 100-share lots
    assert buys.loc["10020", "shares"] == 100           # 30% at 2,000 is 1.5 lots: round down
    assert buys.loc["10010", "fee"] == pytest.approx(500.0)   # 10 bp
    assert led["cash_after"].iloc[-1] == pytest.approx(1_000_000 - 500_500 - 200_200)
    with pytest.raises(PaperError, match="no prices after"):
        fill_date(p, "2026-12-02", cfg)


def test_split_keeps_value_and_doubles_shares(cfg):
    # a 2-for-1 split on 11-30. The "new" download has AdjC on the post-split basis.
    old = Panel(_px({MKT: [100] * 3, "10010": [1000, 1000, 1005]}, DAYS[1:4]))
    new = Panel(_px({MKT: [100] * 5, "10010": [(1000, 500), (1000, 500), (1005, 502.5), (505, 505),
                                                (510, 510)]}, DAYS[1:6]))
    led = start_book(_target({"10010": 0.5}), old, "2026-11-26", 1_000_000, cfg)
    cash = led["cash_after"].iloc[-1]
    v_old = value_series(led, old, cfg).set_index("date")["value"]
    v_new = value_series(led, new, cfg).set_index("date")["value"]
    day = pd.Timestamp("2026-11-30")
    assert v_old.loc[day] == pytest.approx(cash + 500 * 1005)    # before the split, two downloads agree
    assert v_new.loc[day] == pytest.approx(cash + 500 * 1005)
    assert v_new.loc[pd.Timestamp("2026-12-01")] == pytest.approx(cash + 1000 * 505)  # no jump
    assert shares_held(led, new, "2026-11-27") == {"10010": 500}     # before the split
    assert shares_held(led, new, "2026-12-02") == {"10010": 1000}
    sold = rebalance(led, _target({}), new, "2026-12-01", cfg)
    assert sold.iloc[0]["shares"] == 1000 and sold.iloc[0]["position_after"] == 0


def _book(cfg):
    p0 = Panel(_px({MKT: [100] * 6, **{c: [1000] * 6 for c in ("10010", "10020", "10030", "10040")}}))
    return start_book(_target({"10010": 0.3, "10020": 0.3, "10030": 0.3}), p0, "2026-11-26", 1_000_000, cfg)


def test_review_sells_first_and_leaves_kept_names_alone(cfg):
    led = _book(cfg)
    # by the review, 10020 has run up to a 39% weight; 10010 is still near 30%
    p = Panel(_px({MKT: [100] * 6, "10010": [1000] * 6, "10020": [1000, 1000, 1000, 1000, 1500, 1500],
                   "10030": [1000] * 6, "10040": [1000] * 6}))
    rows = rebalance(led, _target({"10010": 0.3, "10020": 0.3, "10040": 0.3}), p, "2026-11-30", cfg,
                     notes={"10030": "sold: Phase 2 verdict fell to weak"})
    by = {(r.code, r.side): r for r in rows.itertuples()}
    assert ("10010", "buy") not in by and ("10010", "sell") not in by      # kept, inside the band
    assert by[("10030", "sell")].note == "sold: Phase 2 verdict fell to weak"
    assert by[("10030", "sell")].position_after == 0
    assert by[("10020", "sell")].note == "trimmed to target weight"
    assert by[("10040", "buy")].note == "new name"
    sides = rows["side"].tolist()
    assert sides.index("buy") > max(i for i, s in enumerate(sides) if s == "sell")
    assert (rows["cash_after"] >= 0).all()
    assert holding_codes(pd.concat([led, rows])) == {"10010", "10020", "10040"}


def test_cash_short_is_recorded_not_borrowed(cfg):
    p = Panel(_px({MKT: [100] * 6, "10010": [1000] * 6, "10040": [1000] * 6}))
    led = start_book(_target({"10010": 0.99}), p, "2026-11-26", 1_000_000, cfg)
    rows = rebalance(led, _target({"10010": 0.99, "10040": 0.3}), p, "2026-11-30", cfg)
    assert rows["side"].tolist() == ["skip"] and "cash short" in rows["note"].iloc[0]


def test_a_review_without_trades_is_still_on_record(cfg):
    led = _book(cfg)
    p = Panel(_px({MKT: [100] * 6, **{c: [1000] * 6 for c in ("10010", "10020", "10030")}}))
    rows = review_book(led, _target({"10010": 0.3, "10020": 0.3, "10030": 0.3}), p, "2026-11-30", cfg,
                       off_cycle=True)
    assert rows["side"].tolist() == ["review"] and rows["note"].iloc[0] == "off-cycle review, 0 trades"
    assert rows["review"].iloc[0] == "2026-11-30"
    with pytest.raises(PaperError, match="must come after"):
        check_review(pd.concat([led, rows]), "2026-11-30", cfg, off_cycle=True)


def test_review_guards(cfg):
    led = _book(cfg)
    with pytest.raises(PaperError, match="July"):
        check_review(led, "2027-03-31", cfg)
    check_review(led, "2027-03-31", cfg, off_cycle=True)
    with pytest.raises(PaperError, match="must come after"):
        check_review(led, "2026-11-20", cfg, off_cycle=True)
    check_review(led, "2027-07-15", cfg)
    july = led.tail(1).assign(review="2027-07-15", trade_date="2027-07-16", side="skip")
    with pytest.raises(PaperError, match="already reviewed"):
        check_review(pd.concat([led, july]), "2027-07-28", cfg)
    rows = rebalance(led, _target({}), Panel(_px({MKT: [100] * 6, "10010": [1000] * 6,
                                                  "10020": [1000] * 6, "10030": [1000] * 6})),
                     "2026-11-30", cfg, off_cycle=True)
    assert rows["note"].str.endswith("off-cycle review").all()


def test_ledger_is_append_only(cfg, tmp_path):
    led = _book(cfg)
    path = append_ledger(cfg, led)
    first = path.read_bytes()
    more = rebalance(led, _target({}), Panel(_px({MKT: [100] * 6, "10010": [1000] * 6,
                                                  "10020": [1000] * 6, "10030": [1000] * 6})),
                     "2026-11-30", cfg)
    append_ledger(cfg, more)
    assert path.read_bytes().startswith(first)
    back = load_ledger(cfg)
    assert len(back) == len(led) + len(more)
    assert back["code"].iloc[1] == led["code"].iloc[1] and back["code"].iloc[0] == ""
    assert holding_codes(back) == set()


def _snapshot():
    t = pd.DataFrame({"code": ["10010", "10020", "10030", "10040", "10050"],
                      "verdict": ["strong", "strong", "strong", "possible", "weak"],
                      "stage": ["scored", "scored", "Step 3: price", "Step 2: earnings quality",
                                "Phase 2 verdict"],
                      "eligible": [True, True, False, False, False]})
    return {"asof": "2026-11-26", "table": t, "portfolio": ["10010"]}


def test_scorecard_groups(cfg):
    p = Panel(_px({MKT: [100, 100, 100, 100, 105, 105], "10010": [100, 100, 100, 100, 110, 110],
                   "10020": [100, 100, 100, 100, 120, 120], "10030": [100, 100, 100, 100, 90, 90],
                   "10040": [100] * 6, "10050": [100, 100, 100, 100, 80, 80]}))
    sc = scorecard([_snapshot()], p, "2026-12-02", cfg)[0]
    t = sc["table"].set_index("group")
    assert sc["fill"] == "2026-11-27"
    assert t.loc["bought", "mean"] == "10.0%" and t.loc["bought", "mean minus TOPIX ETF"] == "5.0%"
    assert t.loc["scored, not bought", "mean"] == "20.0%"
    assert t.loc["stopped at Step 3: price", "mean"] == "-10.0%"
    assert t.loc["stopped at Steps 1-2: quality", "mean"] == "0.0%"
    assert t.loc["Phase 2 strong", "names"] == 3 and t.loc["Phase 2 strong", "mean"] == "6.7%"
    assert t.loc["Phase 2 weak", "mean"] == "-20.0%"


def test_report_ignores_everything_after_the_date(cfg):
    led = _book(cfg)
    base = {MKT: [100, 100, 100, 101, 102, None], "10010": [1000, 1000, 1000, 1010, 1020, None],
            "10020": [1000, 1000, 1000, 990, 980, None], "10030": [1000, 1000, 1000, 1000, 1005, None],
            "10050": [50, 50, 50, 55, 60, None]}
    clean = _px(base)
    # the flood: absurd prices after the date, and a 10-for-1 split that rewrites every past AdjC
    flood = {code: [(c, c / 10) if c is not None else (1e9, 1e8) for c in v] for code, v in base.items()}
    dirty = _px(flood)
    date = "2026-12-01"
    a = build_report(led, Panel(clean), date, [_snapshot()], cfg)
    b = build_report(led, Panel(dirty), date, [_snapshot()], cfg)
    for k in ("summary", "facts", "holdings", "pnl", "reviews"):
        pd.testing.assert_frame_equal(a[k], b[k])
    pd.testing.assert_frame_equal(a["scorecard"][0]["table"], b["scorecard"][0]["table"])
    assert a["series"]["value"].round(4).tolist() == b["series"]["value"].round(4).tolist()


def test_review_refuses_a_phase3_run_without_the_book():
    t = pd.DataFrame({"code": ["10010", "10020"], "incumbent": [False, False]})
    with pytest.raises(PaperError, match="--previous paper"):
        check_previous_used({"10010"}, t)
    check_previous_used({"10010"}, t.assign(incumbent=[True, False]))
    check_previous_used({"10090"}, t)   # the holding left Phase 2 altogether: nothing to check


def test_sell_notes_use_phase3_reasons():
    t = pd.DataFrame({"code": ["10010", "10020", "10030"], "name": ["a", "b", "c"],
                      "forced_sell": ["Phase 2 verdict fell to weak", float("nan"), float("nan")],
                      "stage": ["Phase 2 verdict", "scored", "scored"], "score": [None, 50.0, 60.0]})
    notes = sell_notes({"10010", "10040"}, ["10030"], t)
    assert notes["10010"] == "sold: Phase 2 verdict fell to weak"
    assert notes["10040"] == "no longer a Phase 2 candidate"


def test_demo_runs_all_four_phases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo"]) == 0
    report = (tmp_path / "out" / "paper_report_demo_2027-11-30.md").read_text(encoding="utf-8")
    assert "## Scorecard" in report and "moat-7" in report
    led = load_ledger(dataclasses.replace(Config(), paper_dir=str(tmp_path / "data" / "demo" / "paper")))
    sold = led[(led["side"] == "sell")]
    assert sold["code"].tolist() == ["10010"] and "weak" in sold["note"].iloc[0]
    assert holding_codes(led) == {"10020", "10030", "10040", "10070", "50010"}
