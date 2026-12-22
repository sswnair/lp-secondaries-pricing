# Data

- `wsib/panel.csv`: every fund in WSIB's quarterly private equity reports, March 2023 to June 2026, one row per fund and quarter, as `secondaries panel` reads them from the PDFs. Amounts in US dollars. `initial_date` is WSIB's initial investment date; `tvpi` and `irr` are the report's own figures (blank where it prints N/A or a bound such as "> 100%"). Names are as each report prints them; `wsib.link_funds` links renamed funds when the panel is loaded.
- `market/jefferies.csv`: prices of LP portfolio sales from Jefferies' Global Secondary Market Review, as a fraction of NAV, by period, strategy and fund age, with the share of LP sales that used deferred payments and the average uplift from a deferral. `report`, `page` and `location` say where each figure is printed (text, or the chart and its label).
- `market/reports.csv`: the Jefferies reports and their addresses.
- `market/wsib_context.csv`: WSIB's fund size, private equity allocation and range, the private equity program's returns and benchmark, and Washington's assumed return, each with its source.
- `market/sources.csv`: addresses of the WSIB and actuarial sources.
- `sample/`: S&P 500 price returns by calendar quarter, 10-year Treasury yields at quarter ends, and one pricing day, for `secondaries run --sample` and the tests. No index levels.
- `cache/` (not in the repository): the raw downloads.
