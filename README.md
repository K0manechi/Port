# Port

A TCI-style stock screen for Japan, built in phases. The idea comes from Chris Hohn's rules: own a few businesses with real moats and pricing power, keep them for years, and don't overpay.

This repo holds **Phase 1**: a numbers-only screen over TSE Prime. It finds companies whose accounts look the way a moat business's accounts should look. Phase 2 will read their 有報 to check why.

## Start here

```bash
pip install -r requirements.txt
python -m pytest -q        # 21 tests, a few seconds
python -m moat demo        # synthetic market, no API key needed
```

The demo writes `out/report_demo_2026-11-26.md`. It has planted moat companies that should pass and planted traps that shouldn't: cyclicals, a company whose margins collapsed after 2022, a levered one, a bank, an illiquid name.

## Real data

You need a J-Quants API key (dashboard, API Keys).

```bash
export JQUANTS_API_KEY=...
python -m moat fetch  --asof 2026-11-26
python -m moat screen --asof 2026-11-26 --known known_moats.txt
```

`fetch` downloads three things to `data/raw/` and caches them:

- the company list on that date (`/v2/equities/master`), one request
- prices for the last 60 trading days (`/v2/equities/bars/daily`), one request per weekday, about 65
- every 決算短信 summary for each Prime company outside finance (`/v2/fins/summary`), one request per company, about 1,500

`screen` runs offline on the cache. Change thresholds in `moat/config.py` and re-run it as often as you like.

Before the first real run, copy `known_moats.example.txt` to `known_moats.txt` and write down 10 to 15 companies you're confident have moats. The report tells you where each one landed and which rule stopped it.

## What it checks

| Rule | Passes when | Hohn's rule |
|---|---|---|
| `high_roic` | median after-tax return on non-cash assets is 10% or more, and above 8% in at least 70% of years | 1. Moat first |
| `steady_margin` | median operating margin is 10% or more, with a standard deviation of 5 points or less | 1. Moat first |
| `pricing_power` | average operating margin for fiscal years ending April 2022 or later is no more than 1 point below the average for years ending April 2018 to December 2021 | 2. Pricing power |
| `cash_conversion` | median (CFO + CFI) / net profit is 0.7 or more | 5. Don't overpay |
| `runway` | sales grew at least 2% a year over the window | 4. Think in decades |
| `clean_balance_sheet` | latest equity ratio is 40% or more | 6. Skip what you can't see into |
| `few_losses` | at most one loss year in ten | 1. Moat first |

Before any of that, the universe is TSE Prime, minus banks, brokers, insurers and other finance (33-sector codes 7050, 7100, 7150, 7200), minus names trading under ¥100m a day.

Each company gets a status: `pass`, `near_miss` (failed one rule), `fail`, or `not_enough_data` (fewer than 6 annual reports). Passing names are ranked by a 0 to 100 score, the average percentile rank across the moat metrics.

## Outputs

- `out/screen_<date>.csv`: every company in the universe, all metrics and rule results
- `out/shortlist_<date>.csv`: the passes
- `out/report_<date>.md`: funnel, shortlist, near misses, your known-moat check, thresholds used

## No lookahead

A figure is only used if it was disclosed **before** the screen date. A 決算短信 released at 15:00 on the screen date doesn't count. If a year was restated, the latest version before the screen date wins. `tests/test_point_in_time.py` floods the data with absurd numbers dated after the screen date and checks that nothing changes. A second test checks that the same noise does change results once it's in the past, so the first test can't pass by accident.

## Check these on your first real download

1. **DocType strings.** Annual results are picked by `CurPerType == "FY"` and `DocType` starting with `FYFinancialStatements`. I built this from the V2 docs without calling the live API. If `screen` says no company has enough history, it prints the DocType values it saw. Adjust `annual_reports()` to match.
2. **History depth.** Your plan decides how many years of fins data you get. The screen wants 10 and needs at least 6 (`min_years`).
3. **EqAR scale.** Equity ratio may come back as 0.45 or 45. Both are handled, but spot-check one company.
4. **Rail and infrastructure.** These often run equity ratios under 40%, so `clean_balance_sheet` will knock them out. TCI owns railways. Look at the near misses before deciding the rule is right.
5. **The ROIC figure is conservative.** It counts every liability as capital, so real ROIC is higher. Treat the 10% bar as relative, not absolute.
6. **CFI includes buying securities and acquisitions**, so cash conversion is noisy. The rule uses the median year to dampen that.

## Layout

```
moat/config.py        every threshold, and which of Hohn's rules each one stands for
moat/jquants.py       V2 client (x-api-key), pagination, retries, raw JSON cache
moat/fundamentals.py  parsing, point-in-time annual reports
moat/universe.py      Prime ex-financials, liquidity
moat/metrics.py       ROIC proxy, margins, pricing power, cash conversion, growth
moat/screen.py        rules, status, score, CSV and report
moat/demo.py          synthetic market with known answers and planted traps
tests/                21 tests
```

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Universe and numbers screen | done |
| 2 | Pull 有報 from EDINET, have an LLM read the business and risk sections, score the moat with quotes as evidence | next |
| 3 | Price check (reverse DCF), portfolio of about 10 with a 20% cap, write into the Scorecard sheet | |
| 4 | Paper portfolio, reviewed every July after 有報 season | |

The LLM step in Phase 2 can't be backtested honestly: a model reading a 2016 有報 already knows how that company did afterwards. Only the numbers layer gets a backtest. The rest is judged going forward.

This is a research tool built from public data, not investment advice.
