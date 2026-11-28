# Port

A TCI-style stock screen for Japan, built in phases. The idea comes from Chris Hohn's rules: own a few businesses with real moats and pricing power, keep them for years, and don't overpay.

- **Phase 1** screens TSE Prime on the numbers. It finds companies whose accounts look the way a moat business's accounts should look.
- **Phase 2** reads the latest 有報 of each company that passed (or nearly passed) and scores the moat itself, with every point backed by a quote from the filing.

## Start here

```bash
pip install -r requirements.txt
python -m pytest -q        # 46 tests, a few seconds
python -m moat demo        # both phases on synthetic data, no API keys needed
```

The demo writes two reports to `out/`:

- `report_demo_2026-11-26.md` (Phase 1). Planted moat companies should pass. Planted traps shouldn't: cyclicals, a company whose margins collapsed after 2022, a levered one, a bank, an illiquid name.
- `moat_report_demo_2026-11-26.md` (Phase 2). A fake LLM reads synthetic 有報. One of its quotes is made up (moat-3) and one company gets two runs that disagree (moat-5), so you can see what the checks do with each.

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

## No lookahead (Phase 1)

A figure is only used if it was disclosed **before** the screen date. A 決算短信 released at 15:00 on the screen date doesn't count. If a year was restated, the latest version before the screen date wins. `tests/test_point_in_time.py` floods the data with absurd numbers dated after the screen date and checks that nothing changes. A second test checks that the same noise does change results once it's in the past, so the first test can't pass by accident.

## Check these on your first real download

1. **DocType strings.** Annual results are picked by `CurPerType == "FY"` and `DocType` starting with `FYFinancialStatements`. I built this from the V2 docs without calling the live API. If `screen` says no company has enough history, it prints the DocType values it saw. Adjust `annual_reports()` to match.
2. **History depth.** Your plan decides how many years of fins data you get. The screen wants 10 and needs at least 6 (`min_years`).
3. **EqAR scale.** Equity ratio may come back as 0.45 or 45. Both are handled, but spot-check one company.
4. **Rail and infrastructure.** These often run equity ratios under 40%, so `clean_balance_sheet` will knock them out. TCI owns railways. Look at the near misses before deciding the rule is right.
5. **The ROIC figure is conservative.** It counts every liability as capital, so real ROIC is higher. Treat the 10% bar as relative, not absolute.
6. **CFI includes buying securities and acquisitions**, so cash conversion is noisy. The rule uses the median year to dampen that.

For Phase 2:

7. **Section names.** Sections are found by XBRL element name (`jpcrp_cor:BusinessRisksTextBlock` and so on), with the Japanese label as a fallback. On the first real run, check the `sections_found` column in `moat_<date>.csv`. If most companies show fewer than four, look at one CSV in `data/raw/edinet/docs/` and adjust `SECTIONS` in `moat/yuho.py`.
8. **Read the evidence for your top 10.** The quote check stops made-up quotes. It doesn't stop a real quote being read the wrong way.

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
tests/                46 tests
```

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Universe and numbers screen | done |
| 2 | Read the 有報 with an LLM, score the moat with checked quotes | done |
| 3 | Price check (reverse DCF), about 10 names with a 20% cap, at most 30% and 2 names per moat bucket, a cap on combined overseas sales exposure, a price-correlation report that flags pairs above 0.7, write into the Scorecard sheet | next |
| 4 | Paper portfolio, reviewed every July after 有報 season | |

This is a research tool built from public data, not investment advice.
