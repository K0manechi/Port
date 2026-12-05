# Port

A TCI-style stock screen for Japan, built in phases. The idea comes from Chris Hohn's rules: own a few businesses with real moats and pricing power, keep them for years, and don't overpay.

- **Phase 1** screens TSE Prime on the numbers. It finds companies whose accounts look the way a moat business's accounts should look.
- **Phase 2** reads the latest 有報 of each company that passed (or nearly passed) and scores the moat itself, with every point backed by a quote from the filing.
- **Phase 3** checks the price and builds a portfolio of about 10 names. Hohn decides which businesses qualify, Buffett decides whether the price is right, and TCI's Japan angle adds a small governance bonus.
- **Phase 4** buys each portfolio on paper, reviews it every July and keeps score: against the TOPIX ETF, and gate by gate, so you can see which rules earn their keep.

## Start here

```bash
pip install -r requirements.txt
python -m pytest -q        # 84 tests, about 10 seconds
python -m moat demo        # all four phases on synthetic data, no API keys needed
```

The demo writes four reports to `out/`:

- `report_demo_2026-11-26.md` (Phase 1). Planted moat companies should pass. Planted traps shouldn't: cyclicals, a company whose margins collapsed after 2022, a levered one, a bank, an illiquid name.
- `moat_report_demo_2026-11-26.md` (Phase 2). A fake LLM reads synthetic 有報. One of its quotes is made up (moat-3) and one company gets two runs that disagree (moat-5), so you can see what the checks do with each.
- `portfolio_report_demo_2026-11-26.md` (Phase 3). moat-6 has a real moat at an extreme price and fails the price check. moat-4 is cheap with a big cross-shareholding book and tops the governance score. Three names share one moat bucket, so the 2-name cap drops one, and the two names in another shared bucket get a correlation flag.
- `paper_report_demo_2027-11-30.md` (Phase 4). The book opens the day after the Phase 3 run and is marked a year later on made-up prices. At the July review, moat-1's re-read comes back weak, so it's sold, and moat-7 (held back last time by the bucket cap) takes its place. moat-2 splits 2-for-1 in April and the book's value doesn't jump.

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
| `high_roic` | median after-tax operating profit over (total assets minus excess cash) is 10% or more, and above 8% in at least 70% of years. Excess cash is cash above 2 months of sales. | 1. Moat first |
| `steady_margin` | median operating margin is 10% or more, with a standard deviation of 5 points or less | 1. Moat first |
| `pricing_power` | average operating margin for fiscal years ending April 2022 or later is no more than 1 point below the average for years ending April 2018 to December 2021 | 2. Pricing power |
| `cash_conversion` | median (CFO + CFI) / net profit is 0.7 or more | 5. Don't overpay |
| `runway` | sales grew at least 2% a year over the window | 4. Think in decades |
| `clean_balance_sheet` | latest equity ratio is 40% or more | 6. Skip what you can't see into |
| `few_losses` | at most one loss year in ten | 1. Moat first |

Before any of that, the universe is TSE Prime minus:

- banks, brokers, insurers and other finance (33-sector codes 7050, 7100, 7150, 7200), always
- sectors Hohn avoids: autos 3700, retail 6100, airlines 5150, steel 3450, nonferrous metals 3500, mining 1050, oil and coal 3300, shipping 5100. A code in `allow_codes.txt` comes back anyway (a parts maker filed under 輸送用機器, say).
- codes in `exclude_codes.txt`: telecom, media and ad agencies, which sit inside 情報・通信業 and サービス業 next to good businesses
- names trading under ¥100m a day

Both lists are optional, one code per line, `#` for comments.

Each company gets a status: `pass`, `near_miss` (failed one rule), `fail`, or `not_enough_data` (fewer than 6 annual reports). Passing names are ranked by a 0 to 100 score, the average percentile rank across the moat metrics.

## Outputs

- `out/screen_<date>.csv`: every company in the universe, all metrics and rule results
- `out/shortlist_<date>.csv`: the passes
- `out/report_<date>.md`: funnel, shortlist, near misses, your known-moat check, thresholds used

## Phase 2: reading the 有報

You need two more keys: a free EDINET API key (register with an email on the EDINET site) and an Anthropic API key.

```bash
export EDINET_API_KEY=...
export ANTHROPIC_API_KEY=...
python -m moat read --asof 2026-11-26 --limit 5   # try a few first
python -m moat read --asof 2026-11-26             # everything that passed or nearly passed
```

What it does, in order:

1. Takes the `pass` and `near_miss` companies from `out/screen_<date>.csv`.
2. Finds each one's latest 有価証券報告書 (docTypeCode 120) filed before the screen date. EDINET has no search by company, so it walks the daily document lists for the last 400 days. That's about 285 requests the first time, roughly 20 to 30 minutes. Lists are cached, so later runs only fetch new days.
3. Downloads the filing as CSV (type=5) and pulls four sections: 事業の内容, 経営方針・経営環境及び対処すべき課題等, 事業等のリスク and the MD&A. If the CSV has fewer than two of them, it falls back to the inline XBRL original (type=1).
4. Sends those sections to Claude (default `claude-sonnet-5-5`, change with `--model`) with a fixed rubric and a JSON schema. Each filing is read twice (`--runs`).
5. Checks every quote against the filing. Whitespace and full/half-width differences are ignored, and so is punctuation on a second try. A score whose quote isn't in the text drops to 0. A moat or red flag without a real quote is thrown away.
6. Averages the runs and gives a verdict.

| Criterion (0 to 2) | 2 means |
|---|---|
| `barriers_to_entry` | a named barrier a well-funded rival couldn't copy within about 10 years |
| `pricing_power` | the filing shows price rises or cost pass-through that stuck |
| `runway` | structural demand for 10 to 20 years |
| `disruption_safety` | no specific risk that could break the business model |

| Verdict | Meaning |
|---|---|
| `strong` | total 6 or more out of 8, barriers 1.5 or more, pricing 1 or more |
| `check_by_hand` | the runs scored some criterion 0 and 2. Read that one yourself. |
| `possible` | total 4 or more |
| `weak` | below that |
| `no_filing` / `no_text` | no 有報 found in the window, or no readable sections |

Outputs are `out/moat_<date>.csv` and `out/moat_report_<date>.md`. The report has a ranking and, for every company worth a look, the quotes behind each score.

Each read is cached under `data/llm/`, keyed by filing, model, prompt version and run number. Re-running costs nothing. Changing the prompt (`PROMPT_VERSION` in `moat/reader.py`) or the model starts fresh.

### Why Phase 2 refuses old dates

The model already knows how these companies did after any past filing. A 2019 read is graded with 2026 hindsight, so it isn't a test. `read` refuses a screen date more than 60 days old. `--allow-past` overrides that for looking around, but don't treat the result as evidence the method works. Judge Phase 2 going forward.

## Phase 3: price check and portfolio

```bash
python -m moat portfolio --asof 2026-11-26 --capital 10000000 --known known_moats.txt
python -m moat portfolio --asof 2027-07-15 --previous out/portfolio_2026-11-26.csv   # next July
```

Once the paper book is running (Phase 4), pass `--previous paper` instead: Phase 3 then takes what the book holds now.

It uses the Phase 1 and Phase 2 outputs for that date. With `EDINET_API_KEY` and `JQUANTS_API_KEY` set it fetches what it needs; without them it works from the cache. The first run walks EDINET daily lists 1,500 days back (about 1,070 lists, about 790 more than Phase 2 already cached) to find each company's last 4 有報. That takes about an hour, once.

Each company goes through these gates in order. The report shows where each one stopped and why.

| Step | Passes when | From |
|---|---|---|
| Phase 2 verdict | `strong` or `possible`. `check_by_hand` waits until you mark it in `reviewed_verdicts.csv` (`code,verdict`). | Phase 2 |
| Phase 1 status | `pass`, or a near miss whose only failed rule was the equity ratio | Phase 1 |
| 1. Operating ROIC | median 12% or more over the 有報 years, and no year below 8% | Hohn |
| 2. Earnings quality | (CFO minus capex) / net income median 0.8 or more, capex / D&A median 1.5 or less, net debt / EBITDA under 2 or net cash | Buffett |
| 3. Price | the 10-year FCF growth today's EV implies (reverse DCF, 8% discount, 1% terminal growth, from the last 3 years' average FCF) is at or below the company's 10-year sales growth | Buffett |

Operating ROIC = after-tax operating profit / (equity + interest-bearing debt − excess cash − 投資有価証券). Operating profit doesn't include returns on securities, so they come out of the capital too.

Everyone left gets a 0 to 100 score from percentile ranks:

| Part | Weight | Made of |
|---|---|---|
| Moat | 40% | Phase 1 score and Phase 2 total, half each |
| Earnings quality | 20% | the three Step 2 numbers |
| Value | 25% | growth gap (record minus implied), FCF / EV minus the 10-year JGB yield |
| Governance upside | 15% | net cash plus 政策保有株式 as % of market cap, PBR under 1 with a moat, 5-year payout (lower scores higher), a parent company, share of outside directors (lower scores higher) |

Then the portfolio:

1. Picks by score, at most 2 names per moat bucket, up to 10 names (15 at most). Buckets start as Phase 2's first moat type; fix them in `buckets.csv` (`code,bucket`).
2. Starts from equal weights and trims to the caps: 20% per name, 30% per bucket, 50% weighted overseas sales. What can't be placed stays as cash, and the report says which caps bound.
3. Rounds to 100-share lots for `--capital` yen and shows the cash left. A name where one lot costs more than its weight is flagged.
4. Pulls 3 years of weekly prices for the names picked and the TOPIX ETF (1306), and flags pairs whose correlation is above 0.7, overall or in the market's worst 10% of weeks. A flag never adds or drops a name.
5. With `--previous`, a holding gets 10 bonus points, so a newcomer has to beat it clearly. A holding is sold only if Phase 2 now says `weak`, operating ROIC was under 12% two years running, or the price implies more than twice its growth record. Failing a gate is not a reason to sell.

Outputs: `out/portfolio_<date>.csv` (the names, weights, shares and every part of the score), `out/portfolio_candidates_<date>.csv` (everyone, with the stage they reached) and `out/portfolio_report_<date>.md`. The report ends with every weight and threshold used.

## Phase 4: paper portfolio

Phase 2 can't be backtested, so the method gets judged going forward. Phase 4 buys each Phase 3 portfolio on paper and keeps the record.

```bash
python -m moat paper start  --asof 2026-11-26 --capital 10000000   # the day after the Phase 3 run
python -m moat paper report                                         # any time, default today
# next July: fetch, screen, read, then
python -m moat portfolio --asof 2027-07-15 --previous paper
python -m moat paper review --asof 2027-07-15
```

How it trades:

- Every trade fills at the close of the first trading day after the review date, so run `start` and `review` once that day has closed. Each trade pays 10 bp (`fee_bps`) for commission and slippage.
- `start` buys the portfolio at its target weights for `--capital` yen, in 100-share lots. A book is opened once.
- `review` runs in July only. It sells what left the portfolio and records Phase 3's reason in the ledger. It buys what came in. A holding that stays is left alone unless its weight is more than 5 points off target (`drift_band`).
- Sells go first. Buys go from the biggest weight down while the cash lasts. A buy that doesn't fit is recorded as skipped. The book never borrows.
- `--off-cycle` allows a review in another month, or a second one in the same year. The ledger marks it.
- `start` and `review` refuse a date more than 60 days old, for the same reason Phase 2 does. `--allow-past` overrides that.

Everything is kept in `paper/`:

- `ledger.csv` has every trade, plus one row per review, so a review with nothing to trade is on record too. Rows are only ever added. Commit the folder after every `start` and `review`, and git history shows the record was made at the time and not edited later.
- `snapshots/` has the Phase 3 candidate table and portfolio of each review, frozen.

`report` marks the book with closes up to `--date` and writes `out/paper_report_<date>.md` and `out/paper_value_<date>.csv` (daily cash, positions, value, and the TOPIX ETF bought with the same capital). The report shows the return since the first fill and since the last review against the TOPIX ETF (1306), the worst fall from a high, holdings, P&L for every name ever held, turnover at each review and a month-by-month table.

It ends with a scorecard. For each review, every candidate is followed from the first close after it, in groups:

| Group | What it tests |
|---|---|
| `bought` against `scored, not bought` | the score and the caps |
| `stopped at Step 3: price` | the price check. If these good businesses keep beating what was bought, the check is too strict |
| `stopped at Steps 1-2: quality` | the operating ROIC and earnings-quality gates |
| `Phase 2 strong`, `possible`, `weak` | the LLM read |

Groups are equal-weighted. One year of a handful of names is mostly noise, so give it a few Julys before changing a threshold.

Returns are price only. Dividends are left out of the book and the TOPIX ETF alike, so a book that yields more than the market looks a little worse than it is.

## No lookahead (Phase 1)

A figure is only used if it was disclosed **before** the screen date. A 決算短信 released at 15:00 on the screen date doesn't count. If a year was restated, the latest version before the screen date wins. `tests/test_point_in_time.py` floods the data with absurd numbers dated after the screen date and checks that nothing changes. A second test checks that the same noise does change results once it's in the past, so the first test can't pass by accident.

## Check these on your first real download

1. **DocType strings.** Annual results are picked by `CurPerType == "FY"` and `DocType` starting with `FYFinancialStatements`. I built this from the V2 docs without calling the live API. If `screen` says no company has enough history, it prints the DocType values it saw. Adjust `annual_reports()` to match.
2. **History depth.** Your plan decides how many years of fins data you get. The screen wants 10 and needs at least 6 (`min_years`).
3. **EqAR scale.** Equity ratio may come back as 0.45 or 45. Both are handled, but spot-check one company.
4. **Rail and infrastructure.** These often run equity ratios under 40%, so `clean_balance_sheet` will knock them out. TCI owns railways. Look at the near misses before deciding the rule is right.
5. **The Phase 1 ROIC figure is conservative.** It counts every liability and every security as capital, so real ROIC is higher. That's why Phase 1 keeps its looser 10% bar and the 12% bar is applied in Phase 3, where the 有報 gives debt and securities.
6. **CFI includes buying securities and acquisitions**, so cash conversion is noisy. The rule uses the median year to dampen that.

For Phase 2:

7. **Section names.** Sections are found by XBRL element name (`jpcrp_cor:BusinessRisksTextBlock` and so on), with the Japanese label as a fallback. On the first real run, check the `sections_found` column in `moat_<date>.csv`. If most companies show fewer than four, look at one CSV in `data/raw/edinet/docs/` and adjust `SECTIONS` in `moat/yuho.py`.
8. **Read the evidence for your top 10.** The quote check stops made-up quotes. It doesn't stop a real quote being read the wrong way.

For Phase 3:

9. **Financial elements.** Capex, D&A, borrowings, dividends, buybacks and 投資有価証券 are found by `jppfs_cor` / `jpigp_cor` element names, with Japanese labels as a fallback (`moat/facts.py`). Check `detail_years`, `capex_da_median` and `nd_ebitda` in `portfolio_candidates_<date>.csv` for a few companies you know.
10. **政策保有株式.** Read from 株式の保有状況 by label (純投資目的以外 ... 貸借対照表計上額). Where it isn't found, Step 4 falls back to 投資有価証券 and says so in `cross_holdings_source`.
11. **Governance proxies.** Outside directors are counted from the sentence 「社外取締役は○名」 and divided by all officers (男性○名 女性○名), auditors included. A parent is any 「(親会社)」 in 関係会社の状況, listed or not. Both are rough; they carry a small weight.
12. **Overseas sales.** Taken from Phase 2's quote-checked figure. Where the 有報 gave none, 50% is assumed and the report lists those names.
13. **Adjusted prices.** Correlation uses `AdjC` from the daily bars if J-Quants sends it, else the close.

For Phase 4:

14. **Splits.** The book stores real shares and real closes, and turns them into returns with `C / AdjC` from the same download, so a split leaves the value unchanged (tested with a 2-for-1 and a 10-for-1). That depends on J-Quants sending `AdjC`. After a holding splits, check its share count in the report's holdings table.
15. **Fills at the close.** An order placed the morning after a review would fill near the open. The close is used because every name has one in the daily bars. `fee_bps` covers some of the gap.

## Layout

```
moat/config.py        every threshold, and which of Hohn's rules each one stands for
moat/jquants.py       V2 client (x-api-key), pagination, retries, raw JSON cache
moat/fundamentals.py  parsing, point-in-time annual reports
moat/universe.py      Prime ex-financials, liquidity
moat/metrics.py       ROIC proxy, margins, pricing power, cash conversion, growth
moat/screen.py        rules, status, score, CSV and report
moat/demo.py          synthetic market, 有報 text and LLM answers, with planted traps
moat/edinet.py        EDINET API v2 client, daily-list index, latest 有報 per company
moat/yuho.py          section extraction from the CSV or inline XBRL, quote normalising
moat/reader.py        rubric, JSON schema, Claude reader, fake reader for tests
moat/evidence.py      quote check, combining runs, verdicts
moat/phase2.py        Phase 2 pipeline, past-date guard, CSV and report
moat/facts.py         有報 numbers and governance facts, several filings merged by year
moat/valuation.py     reverse DCF
moat/phase3.py        Phase 3 gates, score, report
moat/portfolio.py     picking, caps, lots, correlation, changes since last time
moat/paper.py         paper book: fills, append-only ledger, July reviews, marking, scorecard
tests/                84 tests
```

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Universe and numbers screen | done |
| 2 | Read the 有報 with an LLM, score the moat with checked quotes | done |
| 3 | Price check, score, portfolio with caps, correlation report, yearly rebalancing rules | done |
| 4 | Paper portfolio, reviewed every July after 有報 season, scorecard by gate | done |

This is a research tool built from public data, not investment advice.
