import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from moat.backtest import (backtest_cfg, perf, run_backtest, simulate, strategy_weights)
from moat.backtest_report import analyse, write_backtest
from moat.config import Config
from moat.demo import ASOF, demo_backtest_bars, demo_history, history_from_records, make_demo
from moat.fundamentals import parse_bars, parse_fins, parse_master
from moat.overfit import grid_variants
from moat.screen import RULE_FIELDS, apply_rules, pass_mask, rule_result, run_screen, screen_metrics

CFG = Config(bt_min_enough=10, mc_paths=500, mc_random_portfolios=200,
             of_grid={"min_fcf_conversion": (0.7, 0.9), "min_sales_cagr": (0.02, 0.04),
                      "target_names": (5, 10)})


@pytest.fixture(scope="module")
def demo():
    h = demo_history(CFG)
    return h, analyse(h, CFG)


# ---------------------------------------------------------------- engine

def _toy():
    d = pd.to_datetime(["2020-06-30", "2020-07-31", "2020-08-31", "2020-09-30"])
    prices = pd.DataFrame({"A": [100, 110, 121, 121], "B": [100, 50, np.nan, np.nan],
                           "C": [np.nan, np.nan, 10, 20], "D": [np.nan, 5, 5, 5]}, index=d, dtype=float)
    w0 = pd.DataFrame({"A": [0.5], "B": [0.3], "D": [0.2]})   # D has no price on day 0: stays cash
    w1 = pd.DataFrame({"A": [0.5], "C": [0.5]})
    return prices, [d[0], d[2]], [w0, w1]


def test_simulate_drift_delisting_cash_and_costs():
    prices, rb, w = _toy()
    r, turn = simulate(prices, rb, w, cost_bp=0.0)
    v1 = 0.5 * 1.1 + 0.3 * 0.5 + 0.2                 # D never bought: cash
    v2 = 0.5 * 1.21 + 0.3 * 0.5 + 0.2               # B delisted: frozen at its last close
    assert np.allclose(r[0].to_numpy(), [v1 - 1, v2 / v1 - 1, 0.5 * 1 + 0.5 * 2 - 1])
    end_a = 0.5 * 1.21 / v2                          # A's weight when the period ends; B is cash
    assert math.isclose(turn.iloc[0, 0], 0.8)        # only what could be bought
    assert math.isclose(turn.iloc[1, 0], abs(0.5 - end_a) + 0.5)

    rc, _ = simulate(prices, rb, w, cost_bp=10.0)
    assert math.isclose(rc[0].iloc[0], v1 * (1 - 0.001 * 0.8) - 1)
    assert math.isclose(rc[0].iloc[1], r[0].iloc[1])           # costs only at rebalances
    assert math.isclose(rc[0].iloc[2], 1.5 * (1 - 0.001 * turn.iloc[1, 0]) - 1)


def test_many_portfolios_at_once_match_one_at_a_time():
    prices, rb, w = _toy()
    both = [pd.concat([x, x * 0.5]).reset_index(drop=True) for x in w]
    r, _ = simulate(prices, rb, both, 0.0)
    r1, _ = simulate(prices, rb, [x * 0.5 for x in w], 0.0)
    assert np.allclose(r[1].to_numpy(), r1[0].to_numpy())


def test_perf_numbers():
    r = pd.Series([0.10, -0.50, 0.20, 0.0] * 3,
                  index=pd.date_range("2020-01-31", periods=12, freq="ME"))
    p = perf(r)
    assert math.isclose(p["cagr"], (1.1 * 0.5 * 1.2) ** 3 - 1)
    low = (1.1 * 0.5 * 1.2) ** 2 * 1.1 * 0.5          # after the third -50% month
    assert math.isclose(p["max_dd"], low / 1.1 - 1)    # from the first month's peak of 1.1
    assert p["months"] == 12


# ---------------------------------------------------------------- strategy

def test_pass_mask_matches_status():
    master, fins, bars, _ = make_demo()
    m, f, b = parse_master(master), parse_fins(fins), parse_bars(bars)
    for cfg in (Config(), backtest_cfg(Config()), Config(min_roic_median=0.25)):
        df, _ = screen_metrics(m, f, b, "2023-06-30", cfg)
        out = apply_rules(df, cfg)
        assert pass_mask(df, cfg).sum() == (out["status"] == "pass").sum()
        assert set(df["code"][pass_mask(df, cfg)]) == set(out["code"][out["status"] == "pass"])


def test_pricing_power_only_counts_once_it_can_be_checked(demo):
    h, _ = demo
    for day in h.rebalances:
        passed = set(h.screens[day].query("status == 'pass'")["name"])
        squeezed = {n for n in passed if n.startswith("squeezed")}
        if day.year < 2024:   # two inflation years first show up in May 2024
            assert len(squeezed) == 6, day
        else:
            assert not squeezed, day


def test_rule_fields_are_complete():
    """A rule must only read the Config fields RULE_FIELDS lists: the grid caches on them."""
    master, fins, bars, _ = make_demo()
    df, _ = run_screen(parse_master(master), parse_fins(fins), parse_bars(bars), ASOF, Config())
    base = Config()
    numeric = [f.name for f in dataclasses.fields(Config)
               if isinstance(getattr(base, f.name), (int, float)) and not isinstance(getattr(base, f.name), bool)]
    for rule, fields in RULE_FIELDS.items():
        assert all(hasattr(base, f) for f in fields)
        ref = rule_result(rule, df, base)
        for name in numeric:
            if name in fields:
                continue
            for extreme in (-1e9, 1e9):
                moved = dataclasses.replace(base, **{name: type(getattr(base, name))(extreme)})
                pd.testing.assert_series_equal(rule_result(rule, df, moved), ref, obj=f"{rule} vs {name}")


def test_delisting_and_split(demo):
    h, (b, *_) = demo
    hold = b.holdings.set_index(["rebalance", "code"])
    gone = hold.loc[("2023-06-30", "10080")]
    assert gone["delisted"] and gone["period_return"] > 0.3          # bought out at a premium
    assert "10080" not in set(h.screens[pd.Timestamp("2024-06-28")]["code"])
    assert not hold["big_move"].any()                                # moat-2's split didn't show


def test_unadjusted_prices_would_show_the_split():
    master, fins, _, kinds = make_demo()
    bars = [dict(r, AdjC=r["C"]) for r in demo_backtest_bars(kinds)]   # as if AdjC were missing
    b = run_backtest(history_from_records(master, fins, bars, CFG), CFG)
    flagged = b.holdings[b.holdings["big_move"]]
    assert set(flagged["code"]) == {"10020"}
    assert set(flagged["rebalance"]) == {"2023-06-30"}


def test_beats_the_planted_universe(demo):
    _, (b, *_) = demo
    s = b.stats
    assert s.loc["strategy", "cagr"] > s.loc["universe", "cagr"]
    assert s.loc["strategy", "months"] == 77
    assert (b.years["names"].iloc[:4] == 10).all() and (b.years["names"].iloc[4:] == 7).all()


# ---------------------------------------------------------------- no lookahead

CUT = "2023-06-30"


def _noise(disc: str) -> list[dict]:
    """Absurd results for every company, disclosed on `disc`."""
    master, *_ = make_demo()
    return [{"DiscDate": disc, "Code": m["Code"], "DocType": "FYFinancialStatements_Consolidated_JP",
             "CurPerType": "FY", "CurFYSt": "2022-04-01", "CurFYEn": "2023-03-31", "Sales": "7",
             "OP": "-7000000000000", "NP": "-7000000000000", "TA": "3", "CashEq": "0", "ShEq": "1",
             "EqAR": "0.002", "CFO": "-1", "CFI": "-1"} for m in master]


def _flooded(disc: str, starve_from: str):
    master, fins, _, kinds = make_demo()
    bars = [dict(r, Va="1") if r["Date"] >= starve_from else r for r in demo_backtest_bars(kinds)]
    return history_from_records(master, fins + _noise(disc), bars, CFG)


def test_nothing_after_a_rebalance_changes_it(demo):
    h, (b, *_) = demo
    # restatements out on the rebalance day itself or later, and no trading after it
    dirty = _flooded(CUT, CUT)
    bt = backtest_cfg(CFG)
    for day in [d for d in h.rebalances if d <= pd.Timestamp(CUT)]:
        pd.testing.assert_frame_equal(h.screens[day], dirty.screens[day])
        pd.testing.assert_series_equal(strategy_weights(h.screens[day], bt),
                                       strategy_weights(dirty.screens[day], bt))
    r2 = run_backtest(dirty, CFG).returns
    upto = b.returns.index <= pd.Timestamp(CUT)
    pd.testing.assert_frame_equal(b.returns[upto], r2[upto])


def test_the_flood_would_matter_a_day_earlier():
    dirty = _flooded("2023-06-29", "2023-06-01")
    s = dirty.screens[pd.Timestamp(CUT)]
    assert dirty.funnels[pd.Timestamp(CUT)]["liquid"] == 0 or (s["status"] == "pass").sum() == 0


# ---------------------------------------------------------------- the checks

def test_grid_live_variant_is_the_strategy(demo):
    _, (b, mc, rnd, g, kel) = demo
    assert np.allclose(g["returns"][0].to_numpy(), b.returns["strategy"].to_numpy())
    assert len(g["table"]) == 8
    sens = g["sensitivity"]
    assert sens["live"].sum() == len(CFG.of_grid)


def test_grid_refuses_fields_it_cant_vary():
    with pytest.raises(ValueError, match="roic_floor"):
        grid_variants(Config(of_grid={"roic_floor": (0.05, 0.08)}))
    v = grid_variants(Config(of_grid={"min_sales_cagr": (0.0, 0.04)}))   # live 0.02 not in the list
    assert v[0] == {"min_sales_cagr": 0.02} and len(v) == 3


def test_monte_carlo_and_random_portfolios(demo):
    _, (b, mc, rnd, g, kel) = demo
    t = mc["table"].set_index("series")
    assert t.loc["strategy", "cagr_p5"] < t.loc["strategy", "cagr_p50"] < t.loc["strategy", "cagr_p95"]
    assert mc["strategy_paths"].shape == (CFG.mc_paths, CFG.mc_horizon_years * 12)
    assert 0 < rnd["p_value"] <= 1 and len(rnd["cagr"]) == CFG.mc_random_portfolios
    # random picks from the ranked universe should land near the equal-weight universe
    assert abs(rnd["cagr_p50"] - b.stats.loc["universe", "cagr"]) < 0.03
    # same seed, same answer
    _, mc2, rnd2, _, kel2 = analyse(demo[0], CFG, grid=False)
    assert np.array_equal(rnd["cagr"], rnd2["cagr"]) and kel["recommended"] == kel2["recommended"]


def test_report(demo, tmp_path):
    _, res = demo
    cfg = dataclasses.replace(CFG, out_dir=str(tmp_path))
    paths = write_backtest(*res, cfg, tag="demo_", synthetic=True)
    text = paths["report"].read_text(encoding="utf-8")
    for part in ["**Synthetic data.**", "## Summary", "## 1. Backtest", "### Year by year", "### Data checks",
                 "1008 moat-8: no price at the period's end", "## 2. Monte Carlo", "### Random portfolios",
                 "## 3. Overfitting", "### One threshold at a time", "Probability of backtest overfitting",
                 "### Deflated Sharpe ratio", "## 4. Kelly", "## What this can't tell you", "kelly_fraction = 0.5"]:
        assert part in text, part
    monthly = pd.read_csv(paths["monthly"], encoding="utf-8-sig")
    assert {"strategy", "universe", "benchmark", "strategy_value"} <= set(monthly.columns)
    assert len(pd.read_csv(paths["grid"], encoding="utf-8-sig")) == 8


# ---------------------------------------------------------------- the J-Quants path

class FakeJQuants:
    """Serves the demo market the way the V2 endpoints would, counting calls."""

    def __init__(self):
        from moat.demo import DELISTED
        self.master_rows, fins, _, kinds = make_demo()
        self.fins, self.delisted, self.calls = fins, DELISTED, []
        self.bars: dict[str, list[dict]] = {}
        for r in demo_backtest_bars(kinds):
            self.bars.setdefault(r["Date"], []).append(r)

    def master(self, date):
        self.calls.append("master")
        return [m for m in self.master_rows if not (m["Code"] in self.delisted and self.delisted[m["Code"]] < date)]

    def fins_summary(self, code):
        self.calls.append("fins")
        return [f for f in self.fins if f["Code"] == code]

    def bars_daily(self, date):
        self.calls.append("bars")
        return self.bars.get(date, [])


def test_load_history_from_jquants_matches_the_demo(demo, tmp_path, monkeypatch):
    from moat.backtest import load_history
    monkeypatch.setattr("moat.jquants.time.sleep", lambda s: None)
    cfg = dataclasses.replace(CFG, data_dir=str(tmp_path), request_pause_s=0.0)
    fake = FakeJQuants()
    h = load_history(cfg, 2020, ASOF, fake)
    assert fake.calls.count("master") == 7
    ref, _ = demo
    assert h.rebalances == ref.rebalances
    pd.testing.assert_frame_equal(h.prices, ref.prices, check_names=False)
    for day in ref.rebalances:
        pd.testing.assert_frame_equal(h.screens[day], ref.screens[day])
    # second run: all from the cache, no calls
    again = load_history(cfg, 2020, ASOF, None)
    pd.testing.assert_frame_equal(again.prices, h.prices)
    assert not any("AdjC" in n for n in again.notes)


def test_load_history_without_cache_or_key(tmp_path):
    from moat.backtest import load_history
    with pytest.raises(FileNotFoundError, match="JQUANTS_API_KEY"):
        load_history(dataclasses.replace(CFG, data_dir=str(tmp_path)), 2020, ASOF, None)
