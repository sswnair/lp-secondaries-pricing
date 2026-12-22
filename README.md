# LP secondaries pricing

[![tests](https://github.com/sswnair/lp-secondaries-pricing/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/lp-secondaries-pricing/actions/workflows/tests.yml)

Values the Washington State Investment Board's (WSIB) buyout fund interests at secondary market prices, fund by fund, the way a secondaries buyer prices LP interests. Everything is real: WSIB's own fund-level reports, Jefferies' published secondary prices, WSIB's returns and allocation, and market data from FRED to the last close.

## What it does

- Reads WSIB's quarterly private equity reports (14 so far, March 2023 to June 2026, 438 to 481 funds each) into a fund-by-quarter panel, checks every strategy subtotal against the parsed rows, and links funds that change name. A run after a download adds any newer report on its own.
- Estimates how buyout funds call capital, distribute and grow at each age, from WSIB's own funds, and projects every fund quarter by quarter in the structure of the Takahashi-Alexander model.
- Calibrates the discount rate to the latest average buyout price in Jefferies' Global Secondary Market Review, values each fund with none above its NAV (as in the market), and checks the model against Jefferies' prices by fund age.
- Moves the values from the report date to the last market close with the S&P 500, and shows the buyer's returns at every price, what moves the value, and what the funds are worth to WSIB at its own assumed return.
- Tests market prices against what followed: WSIB's funds at the 2023 and 2024 market prices against the cash flows WSIB then reported. Tests the cash flow model out of sample.
- Writes an HTML report, plus the CSV files behind it and a `summary.json` that says how current each source is.

## How to run it

```bash
git clone https://github.com/sswnair/lp-secondaries-pricing.git
cd lp-secondaries-pricing
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,pdf]"

secondaries download            # WSIB reports and FRED series into data/cache/
secondaries run                 # values on the last FRED close
secondaries run --sample        # offline, on data/sample
```

`run` writes `output/report.html`, `output/summary.json` and the CSV files behind the report. Options:

- `--vintages 2012-2017` values only those vintages, and `--min-nav 10` only interests with at least $10m of NAV (default 1).
- `--rate 0.15` discounts at a rate you give instead of the market-implied one.
- `--scenario recent`, `base` or `upside` sets the growth case (default `base`).
- `--pricing-date 2026-12-17` values on an earlier day than the last FRED close.

Run `download` and `run` every day and the values follow the market; the website does this every weekday. When WSIB posts a new quarter, `download` saves it and the next `run` reads it into the panel (with `pdfplumber`, the `pdf` extra) and values the funds as of that report. `secondaries panel` rewrites `data/wsib/panel.csv` from every report in the cache, and `python scripts/make_sample.py` refreshes the offline sample. WSIB keeps about ten quarters online and has already taken the 2023 reports down, so the repository keeps the panel. `panel` stops if any strategy subtotal does not match its funds, or if a line with amounts cannot be read.

FRED's graph download sometimes stops answering programs. FRED's API doesn't, and a key is free from [fredaccount.stlouisfed.org](https://fredaccount.stlouisfed.org/apikeys). With the key in `FRED_API_KEY`, `download` uses the API and falls back to the graph download. Every request gets three tries, and nothing is cached unless it reads as a FRED file. `download` fetches the FRED series again every time, and a series that fails keeps its last copy. WSIB's reports don't change once posted, so `download` keeps the ones it has; `--refresh` fetches them again too.

Jefferies publishes its review twice a year as a PDF. Its prices are entered by hand in `data/market/jefferies.csv`, each with its report, page and chart, and WSIB's allocation and returns in `data/market/wsib_context.csv`.

## What the sample shows

A run on December 17, 2026, on WSIB's June 30, 2026 report and market data to that day.

**The funds.** 148 buyout funds with at least $1m of NAV: $33.10bn of NAV and $9.89bn unfunded, vintages 2005 to 2026, 6.1 years old on average by NAV. The ten largest hold 25%. Private equity was 27.6% of WSIB's $196.2bn fund on September 30, 2026, against a range of 18% to 28%.

**Their value.** At secondary market prices the funds are worth $29.88bn, 90.3% of their June 30 NAV. Value falls with age, close to Jefferies' 2024 prices by age:

| Years since vintage | Funds | NAV | Value, % of NAV | Jefferies 2024 |
|---|---|---|---|---|
| 0 to 3 | 34 | $5.59bn | 99.2% | 99% |
| 4 to 6 | 38 | $14.69bn | 93.5% | 96% |
| 7 to 9 | 31 | $9.01bn | 84.6% | 88% |
| 10 to 12 | 16 | $2.41bn | 79.4% | 79% |
| 13 and older | 29 | $1.40bn | 75.8% | 70% |

**What the market implies.** Jefferies put buyout prices at 91% of NAV in the first half of 2026. On WSIB's funds that price gives a buyer an IRR of 12.1% (1.86x) if NAV grows at the WSIB program's 10-year pace of 13.64% a year, and 6.2% (1.37x) at the 2023 to 2026 pace of 7.61%. As prices rose from 84% at the end of 2022, the implied IRR fell from 14.9% to 12.1%, while Treasury yields rose: the premium over the 10-year Treasury narrowed from 9.5 points in mid-2023 to 7.6 points.

![The buyer's IRR implied by market prices, and the 10-year Treasury](docs/implied.svg)

Some of these prices are paid partly later. Jefferies put the average lift from deferred payments at about 4 points in 2024; at that year's implied IRR of 11.8%, that is what paying 39% of the price a year late is worth to a buyer.

**The model against prices by age.** Jefferies reports buyout prices by fund age for 2023 and 2024. With one discount rate and no fund above its NAV, the model reproduces them to within 1.9 and 2.4 points (root mean square), because growth in WSIB's data falls with age: about 1.6 points a year lower for each year of age. With one growth rate for every fund, the model gets the pattern backwards and misses by about 15 points.

![Buyout prices by fund age, 2024: market and model](docs/age_check.svg)

**Returns at each price.** A buyer paying market value is repaid in about six years at the long-run pace. The value moves most with the discount rate (2.5 points higher takes off 6.4 points of NAV), NAV growth (2 points a year less takes off 5.4) and the pace of distributions (25% slower takes off 4.3). A 20% fall in the S&P 500 takes off 3.5.

![The buyer's IRR at each price](docs/returns.svg)

**Value to WSIB.** Discounted at WSIB's 7.25% assumed return, the same cash flows are worth 112.7% of NAV at the long-run pace, $7.44bn more than the market pays: the price of liquidity on WSIB's buyout book. At the recent pace they are worth 86.2%, less than the market pays.

**Did market prices predict the returns that followed?** WSIB's buyout funds at each market price, against the cash flows WSIB reported to June 2026:

| Date | Market price | IRR implied by the price | Realized, rest valued at NAV | Realized, rest at the 2026 price |
|---|---|---|---|---|
| June 2023 | 90% | 13.3% | 10.8% (1.33x) | 7.5% (1.22x) |
| December 2023 | 92% | 12.6% | 10.4% (1.26x) | 6.6% (1.16x) |
| June 2024 | 94% | 12.0% | 10.4% (1.21x) | 5.6% (1.11x) |

![WSIB's buyout funds at each market price, and the returns that followed](docs/backtest.svg)

NAV grew 7.6% a year over the panel, slower than the long-run pace, and two or three years leave little time to earn back a discount taken again at the end.

**The cash flow model out of sample.** Estimated on the reports to September 2024 only, the model's cumulative distributions to June 2026 came in 9% below what WSIB reported, calls 14% below and ending NAV 5% above. With one rate for every fund the misses were 22%, 33% and 7%.

**Since the report date.** The S&P 500 returned -4.0% from June 30 to December 17. NAV moves 0.20% for each 1% the S&P 500 moves in the same quarter (13 quarters, R-squared 0.51), so the June 30 NAVs are moved down 0.80%.

![The funds' secondary market value each trading day since the report date](docs/daily.svg)

## How the code is organized

```
src/secondaries/
  sources.py     downloads: WSIB reports and FRED series, cached in data/cache/
  wsib.py        the WSIB parser, subtotal checks, fund links and quarterly cash flows
  data.py        loads the panel (adding newer reports from the cache), the hand-entered figures and market data
  profiles.py    call, distribution and growth rates by age; the S&P 500 regression
  cashflows.py   the quarterly projection (Takahashi-Alexander structure)
  pricing.py     present values with the NAV cap, IRR, MOIC, implied rates, deferrals, market adjustment
  market.py      Jefferies prices, age buckets and the market-implied rates
  deal.py        holdings, their summary and the buyer's cash
  backtest.py    market prices against what followed, and the out-of-sample forecast check
  pipeline.py    one run from data to results
  charts.py      inline SVG charts
  report.py      the HTML report, summary.json and the CSV files
  cli.py         the command line
data/wsib/panel.csv        WSIB's reports as one row per fund and quarter
data/market/               Jefferies prices and WSIB facts, with report and page
data/sample/               S&P 500 quarterly returns and Treasury yields for --sample
docs/formulas.md           every formula and convention
scripts/                   the README figures and the offline sample
```

The finance is in pure functions with no file or network access. `docs/formulas.md` gives each formula with a worked example.

## Sources

- Washington State Investment Board, Private Equity Portfolio Overview by Strategy, quarterly, March 2023 to June 2026 (prepared by Hamilton Lane): https://sib.wa.gov/reports.html, files `https://sib.wa.gov/docs/reports/quarterly/ir<mmddyy>.pdf`
- Washington State Investment Board, Quarterly Report, September 30, 2026 (allocation, private equity returns and benchmark): https://sib.wa.gov/docs/reports/quarterly/qr093026.pdf
- Washington Office of the State Actuary, 2024 Actuarial Valuation Report, Summary of Key Results (ESSB 5357 and the 7.25% assumed return): https://leg.wa.gov/media/n0tpllbw/i-summary-of-key-results.pdf
- Jefferies, Global Secondary Market Review: [January 2023](https://www.jefferies.com/wp-content/uploads/files/IBBlast/Jefferies-Global_Secondary_Market_Review-January_2023.pdf), [July 2023](https://www.jefferies.com/wp-content/uploads/files/IBBlast/Jefferies_Global_Secondary_Market_Review_July_2023_.pdf), [January 2024](https://www.jefferies.com/wp-content/uploads/sites/4/2024/01/Jefferies-Global-Secondary-Market-Review-January-2024.pdf), [July 2024](https://www.jefferies.com/wp-content/uploads/sites/4/2024/07/Jefferies-Global-Secondary-Market-Review-July-2024.pdf), [January 2025](https://jefferies.com/wp-content/uploads/sites/4/2025/02/Jefferies-Global-Secondary-Market-Review-January-2025.pdf), [July 2025](https://www.jefferies.com/wp-content/uploads/sites/4/2025/08/Jefferies-Global-Secondary-Market-Review-July-2025.pdf), [July 2026](https://www.jefferies.com/wp-content/uploads/sites/4/2026/07/Jefferies-Global-Secondary-Market-Review-July-2026.pdf)
- S&P 500 (SP500), S&P Dow Jones Indices LLC, retrieved from FRED, Federal Reserve Bank of St. Louis: https://fred.stlouisfed.org/series/SP500
- Market yield on US Treasury securities at 10-year constant maturity (DGS10), Board of Governors of the Federal Reserve System, retrieved from FRED: https://fred.stlouisfed.org/series/DGS10
- Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management 28(2).
- Dimson, E. (1979), "Risk Measurement when Shares are Subject to Infrequent Trading", Journal of Financial Economics 7(2).
- CFA Institute, Global Investment Performance Standards (GIPS), 2020 (Modified Dietz returns).

The repository has no S&P 500 levels in it. S&P Dow Jones Indices does not allow its index data to be republished, so `data/sample/` keeps only quarterly returns worked out from it, and the outputs show only returns.

## What it leaves out

- Company-by-company work. A buyer would value the largest companies in the biggest funds one by one; here every fund follows the rates for its age, so a fund with an unusual portfolio is valued like its peers.
- Strategies other than buyout. WSIB's venture and credit funds are mostly old, with too few young funds to estimate rates by age, and Jefferies publishes prices by age for buyout only.
- A buyer's fees, carried interest and fund-level leverage, currency, and taxes. The IRRs are on the fund interests themselves.
- Calls and distributions since the report date. In a secondary trade the price is adjusted for them at closing, so they pass through.
- Uncertainty in the estimates. The 13 quarters cover one market environment, and the standard errors treat fund-quarters as independent, which understates them.

## Tests

```bash
pytest
```

86 tests, offline, in a few seconds. The parser is tested on real rows of WSIB's reports, including a missing parenthesis, a negative NAV and an IRR printed as "> 100%", and a cut-down report shows that a subtotal off by $100 stops the build. Every formula has a test worked by hand: the Modified Dietz return, the pooled rates, the weighted line, the projection over two quarters, present values with and without the NAV cap, IRRs, the deferral formula and its inverse, the market adjustment and a replayed purchase. A full run on the sample checks that the calibration reprices the market, that values add up by fund, age and vintage, that returns fall as the price rises, and that the age profile beats one growth rate. A newer WSIB report in the cache is checked to join the panel. A run on S&P 500 levels set for the test checks that none of them reaches the outputs. The downloads are tested for the API and the graph download, the fallback between them, the tries, the key staying out of every message, and a daily download: it fetches the FRED series again, keeps WSIB's reports, and keeps the last copy of a series that fails.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)
