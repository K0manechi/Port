"""Every threshold the screen uses, in one place.

Each rule points back to one of Hohn's rules (see RULES below and the
"Rules" tab of the TCI-style model portfolio sheet). Change numbers here,
not inside the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# TSE 33-sector codes for financials. Rule 6: banks and other balance
# sheets you can't see into are out.
FINANCIAL_S33 = {
    "7050",  # 銀行業
    "7100",  # 証券、商品先物取引業
    "7150",  # 保険業
    "7200",  # その他金融業
}

# Step 0 (Phase 3 plan): sectors Hohn avoids. Telecom, media and ad agencies
# sit inside 情報・通信業 and サービス業 next to good businesses, so they are
# excluded by code in exclude_codes.txt instead of by sector.
AVOID_S33 = {
    "3700",  # 輸送用機器 (autos)
    "6100",  # 小売業 (retail)
    "5150",  # 空運業 (airlines)
    "3450",  # 鉄鋼
    "3500",  # 非鉄金属
    "1050",  # 鉱業
    "3300",  # 石油・石炭製品
    "5100",  # 海運業
}

PRIME_MARKET_CODE = "0111"


@dataclass
class Config:
    # ---- universe ----
    market_codes: tuple[str, ...] = (PRIME_MARKET_CODE,)
    exclude_s33: frozenset[str] = frozenset(FINANCIAL_S33)   # always out
    avoid_s33: frozenset[str] = frozenset(AVOID_S33)         # out unless allow-listed
    exclude_codes_file: str = "exclude_codes.txt"   # hand list: telecom, media, ad agencies...
    allow_codes_file: str = "allow_codes.txt"       # hand list: avoid-sector names you want anyway
    # 60-day average traded value floor, in yen. Keeps out names you can't
    # build or exit a position in.
    min_avg_traded_value: float = 100_000_000.0
    liquidity_days: int = 60

    # ---- history ----
    years: int = 10           # look-back window, in fiscal years
    min_years: int = 6        # fewer annual reports than this: "not enough data"
    tax_rate: float = 0.30    # for the after-tax return on capital proxy
    # Step 1: cash above this many months of sales is excess and not
    # operating capital
    operating_cash_months: float = 2.0

    # ---- rules (pass thresholds) ----
    # R1 moat: high returns on capital, sustained
    min_roic_median: float = 0.10
    roic_floor: float = 0.08
    min_share_years_above_floor: float = 0.70
    # R1 moat: steady margins
    min_op_margin_median: float = 0.10
    max_op_margin_std: float = 0.05
    # R2 pricing power: margin held through the 2022+ cost inflation
    pre_inflation: tuple[str, str] = ("2018-04-01", "2021-12-31")  # FY end dates
    inflation: tuple[str, str] = ("2022-04-01", "2099-12-31")
    min_years_each_side: int = 2
    min_margin_change: float = -0.01  # at most 1 point of margin lost
    # R1/R5 cash: profits turn into cash
    min_fcf_conversion: float = 0.70
    # R4 runway: still growing
    min_sales_cagr: float = 0.02
    # R6 clean balance sheet
    min_equity_ratio: float = 0.40
    # Moats rarely lose money. One loss year allowed (COVID hit rail and
    # aerospace hard in FY2020).
    max_loss_years: int = 1
    # Rules here don't count against a company when their input is missing. Empty for the
    # live screen; the backtest fills it from bt_optional_rules.
    optional_rules: tuple[str, ...] = ()

    # ---- output ----
    near_miss_fails: int = 1  # also list names failing this many rules

    # ---- J-Quants ----
    base_url: str = "https://api.jquants.com"
    request_pause_s: float = 0.2
    max_retries: int = 5
    data_dir: str = "data"
    out_dir: str = "out"

    # ---- Phase 2: EDINET ----
    edinet_url: str = "https://api.edinet-fsa.go.jp/api/v2"
    edinet_pause_s: float = 1.0
    edinet_lookback_days: int = 400  # covers every fiscal year-end once
    phase2_statuses: tuple[str, ...] = ("pass", "near_miss")

    # ---- Phase 2: LLM read ----
    llm_model: str = "claude-sonnet-5-5"
    llm_runs: int = 2                 # read each filing this many times, compare
    llm_max_tokens: int = 6000
    max_chars_per_section: int = 30_000
    min_quote_chars: int = 8          # shorter quotes prove nothing
    # The LLM already knows how companies did after any past filing, so a
    # read of an old filing is contaminated. Refuse old screen dates.
    max_asof_age_days: int = 60
    # verdicts on the 0-8 total (mean of runs)
    strong_total: float = 6.0
    strong_min_barriers: float = 1.5
    strong_min_pricing: float = 1.0
    possible_total: float = 4.0
    disagree_spread: int = 2          # a criterion scored 0 in one run, 2 in another

    # ---- Phase 3: inputs ----
    phase3_verdicts: tuple[str, ...] = ("strong", "possible")
    reviewed_file: str = "reviewed_verdicts.csv"  # code,verdict: your call on check_by_hand names
    buckets_file: str = "buckets.csv"             # code,bucket: fixes Phase 2's first guess
    phase3_filings: int = 4           # 有報 per company; each holds 2 years, so 4 give 5 years
    phase3_lookback_days: int = 1500  # EDINET daily lists to walk for those filings
    min_detail_years: int = 2         # fewer years of 有報 numbers: "no 有報 data"
    # ---- Step 1: operating ROIC ----
    # NOPAT / (equity + debt - excess cash - investment securities)
    op_roic_median_min: float = 0.12
    op_roic_floor: float = 0.08       # no year below this
    # ---- Step 2: earnings quality ----
    min_fcf_ni: float = 0.80          # (CFO - capex) / net income, median
    max_capex_da: float = 1.50        # capex / D&A, median
    max_nd_ebitda: float = 2.00       # latest year; net cash always passes
    # ---- Step 3: reverse DCF ----
    discount_rate: float = 0.08
    terminal_growth: float = 0.01
    dcf_years: int = 10
    fcf_avg_years: int = 3
    growth_record: str = "sales_cagr"  # Phase 1 column the implied growth is held against
    jgb10y: float = 0.029             # 2.94% on 2026-10-15. Shown, not ranked on: a constant
                                      # subtracted from everyone doesn't move a percentile rank
    # ---- Step 5: weights ----
    w_moat: float = 0.40
    w_quality: float = 0.20
    w_value: float = 0.25
    w_governance: float = 0.15
    # ---- Step 6: portfolio ----
    target_names: int = 10
    max_names: int = 15
    max_weight: float = 0.20
    max_bucket_weight: float = 0.30
    max_bucket_names: int = 2
    max_overseas: float = 0.50        # weighted average overseas sales share
    overseas_unknown: float = 0.50    # assumed where the 有報 gave no figure (flagged)
    lot_size: int = 100
    capital: float = 10_000_000.0     # yen, for rounding to lots
    # ---- Step 7: correlation report ----
    corr_weeks: int = 156
    corr_flag: float = 0.70
    worst_share: float = 0.10         # the market's worst 10% of weeks
    market_proxy: str = "13060"       # TOPIX ETF (1306) as the market
    # ---- Step 8: rebalancing ----
    incumbent_bonus: float = 10.0     # a newcomer must beat a holding by this many points
    extreme_price_multiple: float = 2.0  # sell if implied growth > this x the record

    rule_names: tuple[str, ...] = field(default_factory=lambda: tuple(RULES))

    # ---- Backtest (the numbers layer only: Phase 2 can't be backtested) ----
    # Prime, or the First Section (0101) before the April 2022 market reform
    bt_market_codes: tuple[str, ...] = ("0111", "0101")
    bt_rebalance_month: int = 6       # trade at the close of the month's last trading day
    bt_cost_bp: float = 10.0          # cost of every yen bought or sold, in basis points
    bt_rf: float = 0.0                # yearly cash rate, for Sharpe and Kelly
    # pricing_power compares margins before and after 2022. Before mid-2024 nobody
    # could check it, so a missing value doesn't count against a company.
    bt_optional_rules: tuple[str, ...] = ("pricing_power",)
    bt_min_enough: int = 30           # warn when fewer companies have enough history

    # ---- Monte Carlo ----
    mc_paths: int = 5000
    mc_block_months: int = 12         # resample whole years: keeps runs of good and bad months
    mc_horizon_years: int = 10
    mc_random_portfolios: int = 1000
    mc_seed: int = 7

    # ---- Overfitting ----
    # Every combination is backtested (3^6 = 729). The live thresholds must be in the grid.
    of_grid: dict = field(default_factory=lambda: {
        "min_roic_median": (0.08, 0.10, 0.12),
        "min_op_margin_median": (0.08, 0.10, 0.12),
        "min_fcf_conversion": (0.5, 0.7, 0.9),
        "min_sales_cagr": (0.0, 0.02, 0.04),
        "min_equity_ratio": (0.3, 0.4, 0.5),
        "target_names": (5, 10, 15),
    })
    of_blocks: int = 10               # CSCV: months split into this many blocks (even)

    # ---- Kelly ----
    kelly_fraction: float = 0.5       # half Kelly
    kelly_quantile: float = 0.25      # plan on the lower-quartile bootstrap estimate, not the point
    kelly_max: float = 1.0            # no margin
    kelly_borrow_spread: float = 0.01 # over bt_rf, on money borrowed above 1x (shown, not advised)


# rule id -> (what it checks, which of Hohn's rules it stands for)
RULES: dict[str, tuple[str, str]] = {
    "high_roic": ("median after-tax operating profit / (total assets - excess cash) "
                  ">= min_roic_median, and above roic_floor in most years", "1. Moat first"),
    "steady_margin": ("median operating margin >= min_op_margin_median and "
                      "std <= max_op_margin_std", "1. Moat first"),
    "pricing_power": ("operating margin in inflation years minus pre-inflation "
                      ">= min_margin_change", "2. Pricing power"),
    "cash_conversion": ("median (CFO + CFI) / net profit >= min_fcf_conversion",
                        "5. Don't overpay (earnings must be real cash)"),
    "runway": ("sales CAGR over the window >= min_sales_cagr", "4. Think in decades"),
    "clean_balance_sheet": ("latest equity ratio >= min_equity_ratio",
                            "6. Skip what you can't see into"),
    "few_losses": ("loss years <= max_loss_years", "1. Moat first"),
}
