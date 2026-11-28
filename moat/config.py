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

PRIME_MARKET_CODE = "0111"


@dataclass
class Config:
    # ---- universe ----
    market_codes: tuple[str, ...] = (PRIME_MARKET_CODE,)
    exclude_s33: frozenset[str] = frozenset(FINANCIAL_S33)
    # 60-day average traded value floor, in yen. Keeps out names you can't
    # build or exit a position in.
    min_avg_traded_value: float = 100_000_000.0
    liquidity_days: int = 60

    # ---- history ----
    years: int = 10           # look-back window, in fiscal years
    min_years: int = 6        # fewer annual reports than this: "not enough data"
    tax_rate: float = 0.30    # for the after-tax return on capital proxy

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

    rule_names: tuple[str, ...] = field(default_factory=lambda: tuple(RULES))


# rule id -> (what it checks, which of Hohn's rules it stands for)
RULES: dict[str, tuple[str, str]] = {
    "high_roic": ("median after-tax return on non-cash assets >= min_roic_median, "
                  "and above roic_floor in most years", "1. Moat first"),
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
