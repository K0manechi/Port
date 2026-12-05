"""Monte Carlo, overfitting and Kelly maths on inputs with known answers."""

import math

import numpy as np
import pandas as pd
import pytest

from moat.kelly import growth_rate, kelly_fraction
from moat.montecarlo import block_indices, bootstrap, path_stats, sharpe_ratios
from moat.config import Config
from moat.overfit import (deflated_sharpe, effective_trials, expected_max_sharpe, pbo,
                          probabilistic_sharpe)


# ---------------------------------------------------------------- Monte Carlo

def test_block_indices_are_runs_of_consecutive_months():
    idx = block_indices(n_obs=30, n_paths=50, horizon=25, block=6, rng=np.random.default_rng(0))
    assert idx.shape == (50, 25) and idx.min() >= 0 and idx.max() < 30
    for row in idx:
        for start in range(0, 24, 6):
            run = row[start:start + 6]
            assert all((b - a) % 30 == 1 for a, b in zip(run, run[1:]))


def test_path_stats():
    x = np.array([[0.1, -0.5, 1.0], [0.0, 0.0, 0.0]])
    cagr, dd, g = path_stats(x)
    assert math.isclose(g[0, -1], 1.1)
    assert math.isclose(dd[0], -0.5) and dd[1] == 0.0
    assert math.isclose(cagr[0], 1.1 ** 4 - 1)


def test_bootstrap_of_a_constant_month_is_that_month():
    r = pd.DataFrame({"strategy": [0.01] * 24, "benchmark": [0.005] * 24})
    cfg = Config(mc_paths=100, mc_horizon_years=3)
    out = bootstrap(r, cfg, np.random.default_rng(1))
    t = out["table"].set_index("series")
    assert math.isclose(t.loc["strategy", "cagr_p5"], 1.01 ** 12 - 1)
    assert t.loc["strategy", "max_dd_median"] == 0
    assert (out["behind"]["p_behind_benchmark"] == 0).all()
    assert list(out["behind"]["years"]) == [1, 3]


# ---------------------------------------------------------------- overfitting

def test_pbo_is_high_for_pure_noise_and_low_for_real_skill():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.04, (120, 40))
    assert 0.3 < pbo(noise, 10)["pbo"] < 0.8
    skill = noise.copy()
    skill[:, 7] += 0.03                                   # one variant really is better
    out = pbo(skill, 10)
    assert out["pbo"] < 0.05 and out["p_oos_loss"] < 0.05


def test_pbo_with_identical_variants():
    x = np.tile(np.random.default_rng(0).normal(0, 0.03, (60, 1)), (1, 5))
    out = pbo(x, 10)
    assert out["variants"] == 1 and "pbo" not in out


def test_expected_max_sharpe_grows_with_tries():
    assert expected_max_sharpe(0.01, 1) == 0.0
    a, b = expected_max_sharpe(0.01, 10), expected_max_sharpe(0.01, 1000)
    assert 0 < a < b
    # rule of thumb: best of 1000 normal draws is about 3.2 sd
    assert 3.0 < expected_max_sharpe(1.0, 1000) < 3.5


def test_probabilistic_sharpe():
    assert math.isclose(probabilistic_sharpe(0.2, 0.2, 120, 0.0, 3.0), 0.5)
    assert probabilistic_sharpe(0.3, 0.0, 120, 0.0, 3.0) > 0.99
    # fat left tails make the same Sharpe less convincing
    assert probabilistic_sharpe(0.2, 0.0, 60, -1.5, 9.0) < probabilistic_sharpe(0.2, 0.0, 60, 0.0, 3.0)


def test_deflated_sharpe_falls_with_independent_tries():
    rng = np.random.default_rng(5)
    base = rng.normal(0.01, 0.04, (120, 1))
    few = np.hstack([base, rng.normal(0, 0.04, (120, 3))])
    many = np.hstack([base, rng.normal(0, 0.04, (120, 300))])
    d_few, d_many = deflated_sharpe(few), deflated_sharpe(many)
    assert d_many["live_dsr_eff"] < d_few["live_dsr_eff"] <= d_few["live_psr"]
    # correlated copies are worth about one try
    copies = base + rng.normal(0, 0.001, (120, 50))
    rho, n_eff = effective_trials(copies)
    assert rho > 0.99 and n_eff < 2


def test_sharpe_ratios():
    x = np.array([[0.01, 0.0], [0.03, 0.0], [0.02, 0.0]])
    sr = sharpe_ratios(x)
    assert math.isclose(sr[0], 0.02 / 0.01 * math.sqrt(12)) and sr[1] == 0.0


# ---------------------------------------------------------------- Kelly

def test_kelly_matches_mean_over_variance_for_small_bets():
    rng = np.random.default_rng(2)
    r = rng.normal(0.01, 0.05, 200_000)
    f = kelly_fraction(r)[0]
    assert abs(f - r.mean() / r.var()) / f < 0.05
    fs = np.linspace(0, 2 * f, 41)
    g = [growth_rate(r, x, 0.0, 0.0) for x in fs]
    assert abs(fs[int(np.argmax(g))] - f) <= fs[1]          # it really is the top of the curve


def test_kelly_edges():
    assert kelly_fraction(np.array([-0.01, -0.02, 0.01]))[0] == 0.0          # no edge: nothing
    assert kelly_fraction(np.array([0.01, 0.02, 0.03]), f_max=10)[0] == pytest.approx(10.0)  # never loses
    # a month of -50% caps leverage below 2x however good the rest is
    assert kelly_fraction(np.array([0.2] * 20 + [-0.5]))[0] < 2.0
    # a costly loan above 1x pulls the answer back toward 1
    r = np.random.default_rng(4).normal(0.01, 0.05, 5000)
    assert kelly_fraction(r, 0.0, 0.01)[0] < kelly_fraction(r, 0.0, 0.0)[0]
    # many samples at once
    two = kelly_fraction(np.vstack([r, -r]))
    assert two.shape == (2,) and two[1] == 0.0
