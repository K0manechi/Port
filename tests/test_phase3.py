import dataclasses
import math

import pandas as pd
import pytest

from moat.config import Config
from moat.demo import (ASOF, DEMO_BUCKETS, demo_prices, fake_answer, make_demo, make_edinet_demo)
from moat.fundamentals import annual_reports, parse_bars, parse_fins, parse_master, parse_prices
from moat.phase2 import load_candidates, run_from_sources, write_phase2
from moat.phase3 import (build_portfolio, load_details, load_phase_outputs, read_pairs, run_phase3,
                         write_phase3)
from moat.reader import FakeReader
from moat.screen import run_screen, write_outputs


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """Phases 1 and 2 on the demo market, then everything Phase 3 needs."""
    tmp = tmp_path_factory.mktemp("p3")
    cfg = Config(out_dir=str(tmp / "out"), data_dir=str(tmp / "data"), edinet_pause_s=0.0,
                 capital=30_000_000.0)
    master, fins, bars, kinds = make_demo()
    f = parse_fins(fins)
    result, funnel = run_screen(parse_master(master), f, parse_bars(bars), ASOF, cfg)
    write_outputs(result, funnel, ASOF, cfg)
    df, ev, fn = run_from_sources(cfg, ASOF, load_candidates(cfg, ASOF), make_edinet_demo(kinds),
                                  FakeReader(fake_answer(kinds)))
    write_phase2(df, ev, fn, ASOF, cfg)
    screen, moat = load_phase_outputs(cfg, ASOF)
    details = load_details(cfg, ASOF, moat["code"].tolist(), make_edinet_demo(kinds))
    prices = parse_prices(demo_prices(moat["code"].tolist(), DEMO_BUCKETS))
    return dict(cfg=cfg, screen=screen, moat=moat, annual=annual_reports(f, ASOF), details=details,
                prices=prices, kinds=kinds, fins=f)


def _run(i, cfg=None, previous=None, reviewed=None, details=None, prices=None):
    cfg = cfg or i["cfg"]
    table, funnel = run_phase3(i["screen"], i["moat"], i["annual"], details or i["details"], cfg,
                               reviewed=reviewed, buckets=DEMO_BUCKETS, previous=previous)
    p = i["prices"] if prices is None else prices
    result = build_portfolio(table, cfg, lambda codes: p[p["code"].isin(codes)], ASOF, previous)
    return table, funnel, result


def test_four_filings_give_five_years(inputs):
    d = inputs["details"]["10010"]
    assert d["filings"] == 4
    # filings for FY ending Mar 2023 to Mar 2026, each with its prior year: Mar 2022 to Mar 2026
    assert d["years"]["fy_end"].tolist() == [f"{y}-03-31" for y in range(2022, 2027)]
    # moat-2's newest filing came from inline XBRL in millions; still matches the truth
    from moat.demo import TRUTH
    got = inputs["details"]["10020"]["years"].set_index("fy_end").loc["2026-03-31"]
    assert math.isclose(got["da"], TRUTH["10020"][-1]["da"], rel_tol=1e-3)


def test_demo_traps(inputs):
    t, funnel, res = _run(inputs)
    st = dict(zip(t["code"], t["stage"]))
    assert st["10060"] == "Step 3: price"              # real moat, extreme price
    assert st["10050"] == "waiting for your review"    # check_by_hand
    assert st["50010"] == "scored"                     # equity ratio 20%, but modest debt
    assert all(st[c] == "Step 2: earnings quality" for c in ["50020", "50030", "50040", "50050"])
    assert all(st[c] == "Phase 2 verdict" for c, k in inputs["kinds"].items() if k == "squeezed")
    s = t.set_index("code")
    # cheap, big cross-shareholding book: tops governance and the overall score
    assert s.loc["10040", "part_governance"] == s["part_governance"].max()
    assert s.loc["10040", "pbr_under_1_with_moat"] == True  # noqa: E712
    assert s.loc["10040", "has_parent"] is True or s.loc["10040", "has_parent"] == True  # noqa: E712
    assert s.loc["10040", "score"] == s["score"].max()
    assert s.loc["10040", "cross_holdings_source"] == "株式の保有状況"


def test_review_file_lets_a_check_by_hand_name_in(inputs):
    t, *_ = _run(inputs, reviewed={"10050": "strong"})
    assert t.set_index("code").loc["10050", "stage"] == "scored"


def test_portfolio_caps_and_lots(inputs):
    cfg = inputs["cfg"]
    _, _, res = _run(inputs)
    port = res["portfolio"]
    assert len(port) == 5
    assert "10070" not in set(port["code"])           # third 'medical licence' name
    assert port["target_weight"].max() <= cfg.max_weight + 1e-9
    assert port.groupby("bucket")["target_weight"].sum().max() <= cfg.max_bucket_weight + 1e-9
    assert (port["shares"] % cfg.lot_size == 0).all()
    assert math.isclose(res["cash_yen"], cfg.capital - port["cost"].sum())
    assert "bucket" in res["bound"]


def test_correlation_flags_same_bucket_pairs(inputs):
    _, _, res = _run(inputs)
    c = res["correlation"]
    flagged = {frozenset((a, b)) for a, b, f in zip(c["a"], c["b"], c["flag"]) if f}
    assert frozenset(("10020", "10030")) in flagged      # both 'installed base'
    assert frozenset(("10020", "50010")) not in flagged


def test_holder_bonus_and_sell_triggers(inputs):
    prev = {"10070", "10060", "50020"}
    t, _, res = _run(inputs, previous=prev)
    s = t.set_index("code")
    assert "over 2x the record" in s.loc["10060", "forced_sell"]   # extreme price: sell
    assert s.loc["50020", "forced_sell"] == "" and s.loc["50020", "eligible"]  # failed a gate, not a trigger
    picked = set(res["portfolio"]["code"])
    assert "10070" in picked and "10010" not in picked  # the +10 kept moat-7 over moat-1
    ch = res["changes"].set_index("code")
    assert ch.loc["10060", "why"].startswith("sold:")


def test_no_lookahead(inputs):
    """Filings and prices after the screen date must not change anything."""
    cfg = inputs["cfg"]
    kinds = inputs["kinds"]
    clean = make_edinet_demo(kinds)
    for day in ("2026-11-27", "2026-09-01"):  # drop the late and the withdrawn filing
        clean.lists.pop(day, None)
    c2 = dataclasses.replace(cfg, data_dir=cfg.data_dir + "_clean")
    details_clean = load_details(c2, ASOF, inputs["moat"]["code"].tolist(), clean)
    p = inputs["prices"]
    t1, _, r1 = _run(inputs)
    t2, _, r2 = _run(inputs, details=details_clean, prices=p[p["date"] <= pd.Timestamp(ASOF)])
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(r1["portfolio"], r2["portfolio"])
    pd.testing.assert_frame_equal(r1["correlation"], r2["correlation"])


def test_the_late_filing_would_matter(inputs):
    cfg = dataclasses.replace(inputs["cfg"], data_dir=inputs["cfg"].data_dir + "_late")
    later = load_details(cfg, "2026-12-01", inputs["moat"]["code"].tolist(), make_edinet_demo(inputs["kinds"]))
    t, *_ = _run(inputs, details=later)
    assert t.set_index("code").loc["10070", "stage"] != "scored"


def test_report(inputs, tmp_path):
    cfg = dataclasses.replace(inputs["cfg"], out_dir=str(tmp_path))
    t, funnel, res = _run(inputs)
    paths = write_phase3(t, funnel, res, ASOF, cfg, known=["10010", "10060", "40010"],
                         screen=inputs["screen"])
    text = paths["report"].read_text(encoding="utf-8")
    for part in ["## Funnel", "## Portfolio", "## Correlation", "## Ranking", "## Dropped before scoring",
                 "## Your known-moat list", "w_moat = 0.4", "discount_rate = 0.08", "FLAG"]:
        assert part in text, part
    assert "1 of 3 reached Step 5" in text
    out = pd.read_csv(paths["portfolio"], dtype={"code": str}, encoding="utf-8-sig")
    assert {"target_weight", "shares", "bucket", "overseas_share", "score"} <= set(out.columns)


def test_read_pairs(tmp_path):
    f = tmp_path / "buckets.csv"
    f.write_text("code,bucket\n# comment\n1001,rail\n20010,exchange\n", encoding="utf-8")
    assert read_pairs(str(f), "bucket") == {"10010": "rail", "20010": "exchange"}
    assert read_pairs(str(tmp_path / "missing.csv"), "bucket") == {}


def test_holding_that_failed_phase1_is_kept_not_sold(inputs):
    # next July, moat-7 slips to a Phase 1 fail; Phase 2 read it (read --previous)
    screen = inputs["screen"].copy()
    screen.loc[screen["code"] == "10070", "status"] = "fail"
    i = dict(inputs, screen=screen)
    t, *_ = _run(i)
    s = t.set_index("code")
    assert s.loc["10070", "stage"] == "Phase 1 fail" and not s.loc["10070", "eligible"]
    t, _, res = _run(i, previous={"10070"})
    s = t.set_index("code")
    assert s.loc["10070", "eligible"] and s.loc["10070", "forced_sell"] == ""
    assert "10070" in set(res["portfolio"]["code"])    # failing a gate is not a reason to sell


def test_holding_phase2_never_read_is_flagged_not_silently_sold(inputs):
    t, funnel, res = _run(inputs, previous={"10070", "30010"})  # 30010: Phase 1 fail, never read
    s = t.set_index("code")
    assert s.loc["30010", "stage"] == "holding not read in Phase 2"
    assert "read --previous" in s.loc["30010", "why"] and not s.loc["30010", "eligible"]
    assert funnel["holding not read in Phase 2"] == 1
    ch = res["changes"].set_index("code")
    assert ch.loc["30010", "why"] == "dropped out at: holding not read in Phase 2"


def test_no_phase2_companies_is_a_clear_error(inputs):
    with pytest.raises(RuntimeError, match="nothing to score"):
        run_phase3(inputs["screen"], inputs["moat"].iloc[0:0], inputs["annual"], {}, inputs["cfg"])


def test_no_filing_numbers_at_all_still_writes_a_report(inputs, tmp_path):
    # e.g. no EDINET key and an empty cache: every company stops at "no 有報 data"
    cfg = dataclasses.replace(inputs["cfg"], out_dir=str(tmp_path))
    t, funnel, res = _run(inputs, details={"none": None})
    assert (t["stage"].isin(["no 有報 data", "waiting for your review", "Phase 2 verdict"])).all()
    paths = write_phase3(t, funnel, res, ASOF, cfg)
    assert "## Dropped before scoring" in paths["report"].read_text(encoding="utf-8")
