import dataclasses
import datetime as dt

import pytest

from moat.config import Config
from moat.demo import ASOF, fake_answer, make_demo, make_edinet_demo
from moat.fundamentals import parse_bars, parse_fins, parse_master
from moat.phase2 import (LookaheadError, check_asof, load_candidates, run_from_sources,
                         write_phase2)
from moat.reader import FakeReader
from moat.screen import run_screen, write_outputs


@pytest.fixture
def demo(tmp_path):
    cfg = Config(out_dir=str(tmp_path / "out"), data_dir=str(tmp_path / "data"), edinet_pause_s=0.0)
    master, fins, bars, kinds = make_demo()
    result, funnel = run_screen(parse_master(master), parse_fins(fins), parse_bars(bars), ASOF, cfg)
    write_outputs(result, funnel, ASOF, cfg)
    return cfg, kinds


def _run(cfg, kinds):
    candidates = load_candidates(cfg, ASOF)
    edinet = make_edinet_demo(kinds)
    reader = FakeReader(fake_answer(kinds))
    df, evidence, funnel = run_from_sources(cfg, ASOF, candidates, edinet, reader)
    return df, evidence, funnel, edinet, reader


def test_candidates_are_pass_and_near_miss(demo):
    cfg, kinds = demo
    c = load_candidates(cfg, ASOF)
    assert set(c["status"]) == {"pass", "near_miss"} and len(c) == 19


def test_end_to_end_verdicts(demo):
    cfg, kinds = demo
    df, evidence, funnel, edinet, reader = _run(cfg, kinds)
    v = dict(zip(df["code"], df["verdict"]))
    for code in ["10010", "10020", "10040", "10060", "10070"]:
        assert v[code] == "strong", code
    assert v["10030"] == "possible"       # its pricing quote was made up
    assert v["10050"] == "check_by_hand"  # runs disagreed on barriers
    assert v["10080"] == "no_filing"
    assert all(v[c] == "weak" for c, k in kinds.items() if k == "squeezed" and c in v)
    row = df.set_index("code").loc["10030"]
    assert row["pricing_power"] == 0 and row["unverified_claims"] == 2
    assert df.set_index("code").loc["10070", "doc_id"] == "S1001007"  # not withdrawn / late
    # moat-2 has no CSV: only the XBRL original was downloaded
    assert ("S1001002", 1) in edinet.doc_calls and ("S1001002", 5) not in edinet.doc_calls
    assert funnel["strong"] == 5 and funnel["candidates"] == 19
    assert len(reader.calls) == 18 * cfg.llm_runs
    assert evidence["10010"]["pricing_power"]


def test_llm_reads_are_cached(demo):
    cfg, kinds = demo
    _run(cfg, kinds)
    df, _, _, _, reader = _run(cfg, kinds)
    assert reader.calls == []
    assert (df["verdict"] == "strong").sum() == 5


def test_more_runs_more_calls(demo):
    cfg, kinds = demo
    cfg3 = dataclasses.replace(cfg, llm_runs=3)
    *_, reader = _run(cfg3, kinds)
    assert len(reader.calls) == 18 * 3


def test_report_shows_quotes(demo):
    cfg, kinds = demo
    df, evidence, funnel, *_ = _run(cfg, kinds)
    paths = write_phase2(df, evidence, funnel, ASOF, cfg)
    text = paths["report"].read_text(encoding="utf-8")
    assert "「販売価格の改定により転嫁を進め、利益率を維持いたしました」" in text
    assert "claims thrown out for quotes not in the filing: 2" in text
    assert "## Not read" in text


def test_old_asof_is_refused():
    cfg = Config()
    today = dt.date(2026, 11, 28)
    check_asof("2026-11-26", cfg, False, today)
    with pytest.raises(LookaheadError, match="leak"):
        check_asof("2024-06-30", cfg, False, today)
    check_asof("2024-06-30", cfg, True, today)


def test_one_failed_read_skips_that_company_only(demo):
    from moat.reader import ReadError
    cfg, kinds = demo

    class Flaky(FakeReader):
        fail = True

        def read(self, name, code, sections):
            if code == "10020" and self.fail:
                self.calls.append((code, 0))
                raise ReadError(f"{code}: the model refused (general_harms)")
            return super().read(name, code, sections)

    candidates = load_candidates(cfg, ASOF)
    reader = Flaky(fake_answer(kinds))
    df, evidence, funnel = run_from_sources(cfg, ASOF, candidates, make_edinet_demo(kinds), reader)
    row = df.set_index("code").loc["10020"]
    assert row["verdict"] == "read_failed" and "general_harms" in row["read_error"]
    assert funnel["read_failed"] == 1 and funnel["strong"] == 4   # everyone else was read
    text = write_phase2(df, evidence, funnel, ASOF, cfg)["report"].read_text(encoding="utf-8")
    assert "read_failed" in text and "general_harms" in text
    # the failure wasn't cached: the next run reads only that company
    reader2 = FakeReader(fake_answer(kinds))
    df2, _, _ = run_from_sources(cfg, ASOF, candidates, make_edinet_demo(kinds), reader2)
    assert {c for c, _ in reader2.calls} == {"10020"}
    assert df2.set_index("code").loc["10020", "verdict"] == "strong"


def test_holdings_are_read_whatever_their_phase1_status(demo, tmp_path):
    from moat.phase2 import read_previous
    cfg, kinds = demo
    prev = tmp_path / "portfolio.csv"
    prev.write_text("code,name,target_weight\n30010,cyclical one,0.1\n2001,illiquid one,0.1\n10010,m,0.1\n",
                    encoding="utf-8-sig")
    holdings = read_previous(str(prev))
    assert holdings["code"].tolist() == ["30010", "20010", "10010"]
    c = load_candidates(cfg, ASOF, holdings=holdings).set_index("code")
    assert c.loc["30010", "status"] == "fail"           # failed Phase 1, still read
    assert c.loc["20010", "status"] == "not_screened"   # dropped before the screen, still read
    assert c.loc["20010", "name"] == "illiquid one"
    assert len(c) == 19 + 2                             # 10010 was a candidate anyway
    assert read_previous(None).empty
