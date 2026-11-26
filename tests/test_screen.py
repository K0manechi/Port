from pathlib import Path

from moat.config import Config
from moat.demo import ASOF, make_demo
from moat.fundamentals import parse_bars, parse_fins, parse_master
from moat.screen import known_moat_check, read_known, run_screen, write_outputs


def _run(cfg=None):
    master, fins, bars, kinds = make_demo()
    cfg = cfg or Config()
    m = parse_master(master)
    result, funnel = run_screen(m, parse_fins(fins), parse_bars(bars), ASOF, cfg)
    return result, funnel, kinds, m


def test_archetypes_land_where_they_should():
    result, funnel, kinds, _ = _run()
    status = dict(zip(result["code"], result["status"]))
    for code, kind in kinds.items():
        if kind == "moat":
            assert status[code] == "pass", code
        elif kind in ("bank", "standard", "illiquid"):
            assert code not in status, code       # removed before scoring
        else:
            assert status[code] != "pass", (code, kind)
    assert funnel["listed"] == len(kinds)


def test_levered_fails_only_the_balance_sheet_rule():
    result, *_ = _run()
    lev = result[result["name"].str.startswith("levered")]
    assert (lev["failed_rules"] == "clean_balance_sheet").all()
    assert (lev["status"] == "near_miss").all()


def test_irregular_year_did_not_leak_in():
    result, *_ = _run()
    row = result[result["code"] == "40010"].iloc[0]
    assert row["loss_years"] == 0


def test_thresholds_move_results():
    strict = Config(min_roic_median=0.50)
    result, *_ = _run(strict)
    assert (result["status"] == "pass").sum() == 0


def test_outputs_and_known_list(tmp_path: Path):
    result, funnel, _, m = _run()
    known_file = tmp_path / "known.txt"
    known_file.write_text("1001  # moat-1\n2001\n\n9999\n", encoding="utf-8")
    codes = read_known(str(known_file))
    assert codes == ["10010", "20010", "99990"]
    known = known_moat_check(result, m, codes)
    assert known["status"].tolist()[0] == "pass"
    assert "dropped" in known["status"].tolist()[1]
    assert known["status"].tolist()[2] == "not in master list"
    cfg = Config(out_dir=str(tmp_path / "out"))
    paths = write_outputs(result, funnel, ASOF, cfg, known=known)
    text = paths["report"].read_text(encoding="utf-8")
    assert "## Shortlist (8)" in text and "1 of 3 passed" in text
    assert paths["shortlist"].read_text(encoding="utf-8-sig").count("\n") == 9  # header + 8
