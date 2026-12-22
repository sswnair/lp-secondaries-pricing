"""The HTML report (an investment committee memo), summary.json and the CSV
files behind them.

The report is one self-contained file: charts are inline SVG, and the styles
and the small script for hover readouts are inline. Nothing loads from the
network. It shows S&P 500 returns but never index levels.
"""

from __future__ import annotations

import html
import json
import math
import pathlib

import numpy as np
import pandas as pd

from . import charts
from .market import BUCKET_LABELS
from .pipeline import SCENARIOS, Results
from .profiles import annual

SCENARIO_NAMES = {"recent": "Recent pace", "base": "Long-run pace", "upside": "Benchmark pace"}


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def pct(x, digits: int = 1, sign: bool = False) -> str:
    if not finite(x):
        return "n/a"
    value = round(float(x) * 100, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}%"


def points(x, digits: int = 1, sign: bool = False) -> str:
    """A difference of two percentages, in percentage points."""
    if not finite(x):
        return "n/a"
    value = round(float(x) * 100, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}"


def bn(x, digits: int = 2) -> str:
    if not finite(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x) / 1e9:,.{digits}f}bn"


def mn(x, digits: int = 0) -> str:
    if not finite(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x) / 1e6:,.{digits}f}m"


def mult(x) -> str:
    return f"{x:.2f}x" if finite(x) else "n/a"


def day(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts:%B} {ts.day}, {ts.year}"


def short_q(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts:%b} {ts.year}"


def month_day(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts:%B} {ts.day}"


def month_year(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts:%B} {ts.year}"


def years_text(x) -> str:
    """Years in quarter steps without trailing zeros: 6.0 -> '6', 7.25 -> '7.25'."""
    return f"{x:.2f}".rstrip("0").rstrip(".") if finite(x) else "n/a"


def count_words(x) -> str:
    """Whole numbers up to ten in words, anything else in digits."""
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    return words[int(x)] if float(x).is_integer() and 0 <= x <= 10 else f"{x:g}"


def period_words(period: str) -> str:
    """'H1 2026' -> 'the first half of 2026'; 'FY 2024' -> '2024'."""
    kind, year = period.split()
    return {"H1": f"the first half of {year}", "H2": f"the second half of {year}"}.get(kind, year)


def headline(r: Results) -> dict:
    """The numbers the command line prints and summary.json carries."""
    v, s = r.valuation, r.portfolio_summary
    return {
        "reference_date": str(r.roll["reference_date"].date()), "pricing_date": str(r.roll["pricing_date"].date()),
        "market_source": r.dataset.market.source, "funds": s["funds"], "nav": s["nav"], "unfunded": s["unfunded"],
        "vintage_from": s["vintage_from"], "vintage_to": s["vintage_to"], "scenario": r.options.scenario,
        "valuation_rate": v["rate"], "rate_source": v["rate_source"], "value": v["value"], "value_dollars": v["value_dollars"],
        "irr": v["irr_by_scenario"], "moic": v["moic_by_scenario"], "payback_years": v["payback"],
        "market_price": r.market_rates["price"], "market_period": r.market_rates["period"],
        "market_rates": {k: r.market_rates[k] for k in SCENARIOS}, "growth_levels": r.levels,
        "hold_value": r.holder["hold_value"], "assumed_return": r.holder["assumed_return"],
        "value_by_age": {k: float(x) for k, x in r.by_age["price"].dropna().items()},
        "sp500_since_reference": r.roll["sp500_since"], "market_adjustment": r.roll["factor"],
        "beta": r.regression["beta"], "alpha_quarterly": r.regression["alpha"],
        "age_check_rmse": {k: c["shaped"]["rmse"] for k, c in r.age_checks.items()},
        "age_check_rmse_constant_growth": {k: c["constant"]["rmse"] for k, c in r.age_checks.items()},
        "data_as_of": {"wsib_report": str(r.as_of["wsib_report"].date()), "jefferies": r.as_of["jefferies"],
                       "market_data": str(r.as_of["market_data"].date()), "market_source": r.as_of["market_source"],
                       "wsib_quarterly_report": str(pd.Timestamp(r.as_of["wsib_quarterly_report"]).date())},
    }


CSS = """
:root { color-scheme: light; --surface: #ffffff; --page: #f9f9f9; --ink: #191919; --ink-2: #666666; --ink-3: #8a8a8a;
  --grid: #e7e7e7; --axis: #c2c2c2; --rule: #e4e3df; --border: rgba(11,11,11,0.10);
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --good: #006c10; --bad: #dc3c3d; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; --surface: #191919; --page: #0b0b0b;
  --ink: #efefef; --ink-2: #9c9c9c; --ink-3: #7a7a7a; --grid: #303030; --axis: #474747; --rule: #303030; --border: rgba(255,255,255,0.10);
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --good: #53c556; --bad: #eb6263; } }
:root[data-theme="dark"] { color-scheme: dark; --surface: #191919; --page: #0b0b0b; --ink: #efefef; --ink-2: #9c9c9c; --ink-3: #7a7a7a;
  --grid: #303030; --axis: #474747; --rule: #303030; --border: rgba(255,255,255,0.10);
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --good: #53c556; --bad: #eb6263; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 880px; margin: 0 auto; padding: 32px 20px 64px; }
header h1 { font-size: 26px; line-height: 1.25; margin: 0 0 8px; font-weight: 650; }
header p { margin: 4px 0; color: var(--ink-2); }
h2 { font-size: 19px; margin: 44px 0 10px; font-weight: 650; }
h3 { font-size: 15px; margin: 22px 0 6px; font-weight: 650; }
p { margin: 8px 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 24px 0 8px; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.kpi .label { font-size: 13px; color: var(--ink-2); min-height: 2.7em; }
.kpi .value { font-size: 28px; font-weight: 600; margin: 2px 0; }
.kpi .detail { font-size: 12.5px; color: var(--ink-2); line-height: 1.4; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin: 14px 0; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--rule); text-align: right; font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
td { white-space: nowrap; }
td:first-child { white-space: normal; }
thead th { color: var(--ink-2); font-weight: 600; border-bottom: 1px solid var(--axis); }
.scroll { overflow-x: auto; }
figure.chart { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px 10px; margin: 16px 0; outline: none; }
figure.chart:focus-visible { box-shadow: 0 0 0 2px var(--s1); }
figcaption .title { display: block; font-weight: 600; font-size: 14.5px; }
figcaption .subtitle { display: block; color: var(--ink-2); font-size: 13px; margin-top: 2px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 10px 0 2px; font-size: 13px; color: var(--ink-2); }
.legend .key { display: inline-flex; align-items: center; gap: 6px; }
.plot { position: relative; }
.plot svg { width: 100%; height: auto; display: block; overflow: visible; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.tick { fill: var(--ink-2); font-size: 12px; font-variant-numeric: tabular-nums; }
.ref { stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 6 4; }
.reflabel, .endlabel { fill: var(--ink); font-size: 12px; }
.barlabel { fill: var(--ink-2); font-size: 11px; }
.line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.line.thin { stroke-width: 1.25; opacity: 0.55; }
.dot { stroke-width: 2; }
.dot.ring { stroke: var(--surface); }
.cross { stroke: var(--ink-3); stroke-width: 1; }
.band { fill: var(--ink); opacity: 0.05; }
.tip { position: absolute; display: none; pointer-events: none; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 12.5px; box-shadow: 0 4px 14px rgba(0,0,0,0.12); min-width: 150px; z-index: 2; }
.tip-head { color: var(--ink-2); margin-bottom: 4px; }
.tip-row { display: flex; align-items: center; gap: 6px; white-space: nowrap; }
.tip-row span { color: var(--ink-2); }
details.numbers { margin-top: 8px; font-size: 13px; }
details.numbers summary { cursor: pointer; color: var(--ink-2); }
details.numbers table { margin-top: 6px; }
.note { font-size: 12.5px; color: var(--ink-2); margin: 6px 0 0; }
ul { padding-left: 20px; }
li { margin: 4px 0; }
.muted { color: var(--ink-2); }
footer { margin-top: 48px; color: var(--ink-2); font-size: 13px; border-top: 1px solid var(--rule); padding-top: 12px; }
"""


def kpi(label: str, value: str, detail: str) -> str:
    return f'<div class="kpi"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div><div class="detail">{esc(detail)}</div></div>'


def table(columns, rows, align_left: int = 1) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render(r: Results) -> str:
    h = headline(r)
    v, s, roll, holder = r.valuation, r.portfolio_summary, r.roll, r.holder
    sc = r.options.scenario
    rates = r.market_rates
    hist = r.history
    first_real = hist[~hist["proxy"]].iloc[0]
    last = hist.iloc[-1]
    low = hist.loc[hist["rate"].idxmax()]
    funds = v["funds"].sort_values("nav", ascending=False)
    whole = r.options.vintages is None
    who = "WSIB's buyout funds" if whole else f"WSIB's {r.options.vintages[0]} to {r.options.vintages[1]} buyout funds"
    asof = r.as_of
    ref_md = month_day(roll["reference_date"])
    pace_years = f"{r.panel['quarter'].min().year} to {r.panel['quarter'].max().year}"
    context_day = day(asof["wsib_quarterly_report"])
    assumed = pct(holder["assumed_return"], 2)
    jf = r.dataset.jefferies
    report_dates = pd.to_datetime(jf["report"].dropna().unique(), format="%B %Y")
    out = []
    out.append(f"""<header><h1>{esc(who)} at secondary market prices</h1>
<p>What the secondary market pays for the Washington State Investment Board's buyout fund interests, fund by fund,
priced from WSIB's own reports and Jefferies' secondary market data. NAVs as of {esc(day(roll['reference_date']))};
valued on {esc(day(roll['pricing_date']))}.</p>
<p class="muted">Data as of: WSIB fund report {esc(day(asof['wsib_report']))} ({asof['wsib_reports']} quarterly reports);
Jefferies buyout price {esc(asof['jefferies'])}; S&amp;P 500 and Treasury yields {esc(day(asof['market_data']))}
({'FRED download' if asof['market_source'] == 'cache' else 'the offline sample in data/sample'});
WSIB allocation and returns {esc(day(asof['wsib_quarterly_report']))}.
Valuation rate {esc(pct(v['rate']))}: {('the rate at which WSIB&#x27;s buyout funds, with no fund above its NAV, are worth the ' + esc(rates['period']) + ' market price, ' + SCENARIO_NAMES[sc].lower() + ' case') if v['rate_source'] == 'market' else 'given on the command line'}.</p></header>""")

    mature = r.by_age.reindex(["10-12", "13+"]).dropna(subset=["nav"])
    mature_price = float(mature["value"].sum() / mature["nav"].sum()) if len(mature) else float("nan")
    young = r.by_age.reindex(["0-3"]).dropna(subset=["nav"])
    young_price = float(young["value"].sum() / young["nav"].sum()) if len(young) else float("nan")
    out.append('<div class="kpis">')
    out.append(kpi("Secondary market value", bn(v["value_dollars"], 1), f"{pct(v['value'])} of the {bn(s['nav'], 1)} {ref_md} NAV, with {bn(s['unfunded'], 1)} unfunded"))
    out.append(kpi("Buyer's IRR at that value", pct(v["irr_by_scenario"]["base"]),
                   f"{mult(v['moic_by_scenario']['base'])} at WSIB's 10-year growth pace; {pct(v['irr_by_scenario']['recent'])} at the {pace_years} pace"))
    if finite(mature_price):
        out.append(kpi("Funds 10 years and older", pct(mature_price),
                       f"of NAV, against {pct(young_price)} for funds under four years old" if finite(young_price) else "of NAV"))
    out.append(kpi(f"Value to WSIB at {assumed}", pct(holder["hold_value"]["base"]),
                   f"at its assumed return, long-run pace; {pct(holder['hold_value']['recent'])} at the recent pace"))
    out.append(kpi("Payback in years", years_text(v['payback']['base']), f"for a buyer at market value; {years_text(v['payback']['recent'])} at the recent pace"))
    out.append("</div>")

    # 1. The funds
    out.append("<h2>1. The funds</h2>")
    out.append(f"""<p>{'Every buyout fund' if whole else 'Every buyout fund of those vintages'} in WSIB's {esc(day(roll['reference_date']))}
report with at least {esc(mn(r.options.min_nav))} of NAV: {s['funds']} funds of vintages {s['vintage_from']} to {s['vintage_to']},
{esc(bn(s['nav']))} of NAV and {esc(bn(s['unfunded']))} of unfunded commitments, {s['weighted_age']:.1f} years old on average by NAV.
The ten largest hold {esc(pct(s['top10_share'], 0))} of the NAV; the largest, {esc(s['largest_fund'])}, holds {esc(pct(s['largest_share']))}.
Private equity was {esc(pct(holder['pe_share']))} of WSIB's {esc(bn(holder['ctf'], 1))} commingled trust fund on {esc(context_day)},
against a range of {esc(pct(holder['pe_range'][0], 0))} to {esc(pct(holder['pe_range'][1], 0))}.</p>""")
    ba = r.by_age.dropna(subset=["nav"])
    rows = [(lab, int(x["funds"]), bn(x["nav"]), bn(x["unfunded"]), bn(x["value"]), pct(x["price"]),
             pct(x["jefferies_2024"], 0) if finite(x["jefferies_2024"]) else "") for lab, x in ba.iterrows()]
    out.append('<div class="card"><h3>By years since vintage</h3>' + table(
        ["Years", "Funds", "NAV", "Unfunded", "Value", "Value, % of NAV", "Jefferies 2024"], rows) +
        f'<p class="note">Value on {esc(day(roll["pricing_date"]))} at the {esc(pct(v["rate"]))} rate, as a share of the {ref_md} NAV. '
        f'Jefferies 2024: the average price of buyout funds of that age in Jefferies\' January 2025 review, for comparison.</p></div>')
    bv = r.by_vintage
    rows = [(int(y), int(x["funds"]), bn(x["nav"]), bn(x["unfunded"]), pct(x["price"])) for y, x in bv.iterrows()]
    out.append('<details class="card numbers"><summary>By vintage year</summary>' + table(
        ["Vintage", "Funds", "NAV", "Unfunded", "Value, % of NAV"], rows) + '</details>')
    top = funds.head(10)
    rows = [(f["fund"], f["vintage"], mn(f["nav"]), mn(f["unfunded"]), pct(f["reference_price"]), pct(f["price"])) for _, f in top.iterrows()]
    out.append('<div class="card"><h3>The ten largest interests</h3>' + table(
        ["Fund", "Vintage", "NAV", "Unfunded", f"Value at {ref_md}", f"Value on {roll['pricing_date']:%b} {roll['pricing_date'].day}"], rows) +
        f'<p class="note">Value as a share of the fund\'s {ref_md} NAV. All {s["funds"]} funds are in funds.csv.</p></div>')

    # 2. The market
    out.append("<h2>2. Where the market is</h2>")
    labels = list(hist["period"])
    full_year = [p for p in labels if p.startswith("FY")]
    proxies = list(hist.loc[hist["proxy"], "period"])
    all_px = []
    for when in hist["as_of"]:
        sel = jf[(jf["measure"] == "price") & (jf["strategy"] == "all") & (jf["age_bucket"] == "all") & (jf["as_of"] == when)]
        sel = sel.assign(fy=sel["period"].str.startswith("FY")).sort_values("fy")
        all_px.append(float(sel["value"].iloc[0]) if len(sel) else np.nan)
    out.append(charts.line_chart(
        "market", "Average price of LP portfolio sales", "Percent of NAV, by half-year. Source: Jefferies, Global Secondary Market Review.",
        list(range(len(hist))), labels, [{"name": "Buyout", "y": list(hist["market_price"]), "slot": 1, "markers": "all"},
                                         {"name": "All strategies", "y": all_px, "slot": 2, "markers": "all"}],
        lambda x: pct(x, 0), "Period",
        note=f"Where Jefferies gives only a full-year figure ({', '.join(full_year)}), it stands for the second half." if full_year else None))
    lo, hi = hist["market_price"].idxmin(), hist["market_price"].idxmax()
    if lo < hi < len(hist) - 1:
        path = (f"Buyout prices fell to {pct(hist.loc[lo, 'market_price'], 0)} of NAV in {period_words(hist.loc[lo, 'period'])}, rose to "
                f"{pct(hist.loc[hi, 'market_price'], 0)} by {period_words(hist.loc[hi, 'period'])}, and were "
                f"{pct(last['market_price'], 0)} in {period_words(last['period'])}.")
    else:
        path = (f"Buyout prices ranged from {pct(hist['market_price'].min(), 0)} to {pct(hist['market_price'].max(), 0)} of NAV "
                f"and were {pct(last['market_price'], 0)} in {period_words(last['period'])}.")
    out.append(f"""<p>{esc(path)} To turn a price into a return, the model values
WSIB's buyout funds at each date and finds the discount rate at which they are worth the market price.</p>""")
    out.append(charts.line_chart(
        "implied", "The buyer's IRR implied by market prices, and the 10-year Treasury",
        f"Percent a year. Implied IRR in the {SCENARIO_NAMES[sc].lower()} case, on WSIB's buyout funds at each date.",
        list(range(len(hist))), labels,
        [{"name": "Implied buyer IRR", "y": list(hist["rate"]), "slot": 1, "markers": "all",
          "hollow_points": [i for i, p in enumerate(hist["proxy"]) if p]},
         {"name": "10-year Treasury", "y": list(hist["dgs10"]), "slot": 2, "markers": "all"}],
        lambda x: pct(x, 1), "Period", y_min=0.0,
        note=(f"Hollow points are prices from before the panel starts ({', '.join(proxies)}), applied to WSIB's funds in its first "
              f"report, {month_year(r.panel['quarter'].min())}.") if proxies else None))
    dc = r.deferral_check
    share = jf[jf["measure"] == "deferral_share"].sort_values("as_of").iloc[-1]
    out.append(f"""<p>From {esc(first_real['period'])} to {esc(last['period'])} the implied IRR moved from {esc(pct(first_real['rate']))}
to {esc(pct(last['rate']))}, while the 10-year yield went from {esc(pct(first_real['dgs10'], 2))} to {esc(pct(last['dgs10'], 2))}. The
premium over Treasuries narrowed from {esc(points(first_real['spread']))} to {esc(points(last['spread']))} points. The highest implied
IRR, {esc(pct(low['rate']))}, came with the lowest prices, in {esc(low['period'])}.</p>
<p>Some of these prices are paid partly later. Jefferies counted deferred payments in {esc(pct(share['value'], 0))} of LP sales in
{esc(period_words(share['period']))}, and put their average lift to the price at about {esc(points(dc['uplift'], 0))} points in {esc(dc['period'][-4:])}. At that year's
implied rate of {esc(pct(dc['rate']))}, a {esc(points(dc['uplift'], 0))}-point lift is what paying {esc(pct(dc['fraction_1y'], 0))} of the price
a year late is worth to a buyer, or {esc(pct(dc['fraction_2y'], 0))} two years late.</p>""")

    # 3. The model
    out.append("<h2>3. How the model values a fund</h2>")
    pr = r.profile_table
    line = r.growth_fit
    out.append(f"""<p>Each fund is projected quarter by quarter in the structure of the Takahashi-Alexander model: a share of the
unfunded commitment is called, a share of NAV is distributed, and NAV grows. The shares depend on the fund's age and come from
{asof['wsib_reports']} WSIB reports ({esc(short_q(r.panel['quarter'].min()))} to {esc(short_q(r.panel['quarter'].max()))}),
pooled over {int(pr['observations'].sum()):,} fund-quarters of buyout funds. Growth falls in a straight line with age, fitted by
weighted least squares on the same data: {esc(pct(annual(line['intercept'])))} a year for a new fund and about
{esc(points(-line['slope'] * 4))} points a year lower for each year of age (standard error {esc(points(line['se_slope'] * 4, 1))}).
The growth case then sets its level. As in the market, no fund is valued above its NAV: Jefferies found fewer than 1% of funds
priced above NAV in the first half of 2023.</p>""")
    bucket_labels = [f"{int(a)}-{int(b)}" if np.isfinite(b) else f"{int(a)}+" for a, b in zip(pr["age_from"], pr["age_to"])]
    out.append(charts.bar_chart(
        "rates", "How buyout funds call and distribute capital by age",
        "Percent a quarter, pooled over WSIB's buyout funds. Calls are a share of unfunded commitment; distributions a share of NAV.",
        bucket_labels, [{"name": "Capital called", "y": list(pr["contribution_rate"]), "slot": 1},
                        {"name": "Distributed", "y": list(pr["distribution_rate"]), "slot": 2}],
        lambda x: pct(x, 1), "Fund age (years)", value_labels=False))
    ages = np.arange(0, 21)
    fitted = [annual(float(r.profile.growth(a))) for a in ages]
    shaped = [annual(float(r.scenario_profiles[sc].growth(a))) for a in ages]
    bucket_growth = [np.nan] * len(ages)
    for _, row in pr.iterrows():
        a = int(round(row["mean_age"])) if np.isfinite(row["mean_age"]) else None
        if a is not None and a <= 20:
            bucket_growth[a] = annual(row["growth"])
    out.append(charts.line_chart(
        "growth", "NAV growth by fund age",
        f"Percent a year. Dots are pooled growth by age bucket; lines are the fitted line and the {SCENARIO_NAMES[sc].lower()} case.",
        list(ages), [str(a) for a in ages],
        [{"name": "Pooled, by age bucket", "y": bucket_growth, "slot": 1, "line": False, "markers": "all"},
         {"name": "Fitted line", "y": fitted, "slot": 2},
         {"name": SCENARIO_NAMES[sc], "y": shaped, "slot": 3}],
        lambda x: pct(x, 0), "Fund age (years)", tick_every=2, end_labels=False,
        note="Growth is capped at its age-15 value for older funds. The 15+ bucket sits at its average age, "
             f"{pr['mean_age'].iloc[-1]:.0f} years, and is off the chart at {pct(annual(pr['growth'].iloc[-1]), 0)}."))
    for period, chk in r.age_checks.items():
        t = chk["shaped"]["table"]
        tc = chk["constant"]["table"]
        out.append(charts.dot_chart(
            f"age-{period[-4:]}", f"Buyout prices by fund age, {period}: market and model",
            f"Percent of NAV. One discount rate ({pct(chk['shaped']['rate'])}), no fund above its NAV, fitted to the {pct(chk['average'], 0)} average, "
            f"on WSIB's buyout funds at {short_q(chk['as_of'])}.",
            list(BUCKET_LABELS), [{"name": "Jefferies", "y": list(t["market"]), "slot": 1},
                                  {"name": "Model", "y": list(t["model"]), "slot": 2},
                                  {"name": "Model, one growth rate for all ages", "y": list(tc["model"]), "slot": 3, "hollow": True}],
            lambda x: pct(x, 0), "Years since vintage", connect=True,
            note=f"Root mean square gap: {points(chk['shaped']['rmse'])} points for the model, "
                 f"{points(chk['constant']['rmse'])} points with one growth rate for all ages."))
    c23, c24 = r.age_checks["FY 2023"], r.age_checks["FY 2024"]
    out.append(f"""<p>Jefferies reports buyout prices by fund age for 2023 and 2024. With growth falling with age, one discount
rate reproduces them to within {esc(points(c23['shaped']['rmse']))} and {esc(points(c24['shaped']['rmse']))} points (root mean square).
If every fund grew at the same rate, the model would value young funds below old ones, the opposite of the market, and miss by
{esc(points(c23['constant']['rmse']))} and {esc(points(c24['constant']['rmse']))} points. The age pattern in secondary prices is
mostly an age pattern in expected growth.</p>""")

    # 4. Value and returns
    out.append("<h2>4. Value and returns</h2>")
    out.append(f"""<p>The growth cases set how fast NAV grows; the shape by age stays the panel's. All three levels are WSIB's own figures.</p><ul>
<li><strong>Recent pace</strong>: {esc(pct(r.levels['recent'], 2))} a year, the pooled growth of WSIB's buyout NAV over the panel.</li>
<li><strong>Long-run pace</strong>: {esc(pct(r.levels['base'], 2))}, the WSIB private equity program's 10-year return to {esc(context_day)}.</li>
<li><strong>Benchmark pace</strong>: {esc(pct(r.levels['upside'], 2))}, the program's 10-year benchmark (MSCI ACWI IMI, lagged a quarter, plus 3 points).</li></ul>
<p>At the {esc(rates['period'])} buyout price of {esc(pct(rates['price'], 0))}, WSIB's buyout funds imply a buyer's IRR of
{esc(pct(rates['recent']))}, {esc(pct(rates['base']))} and {esc(pct(rates['upside']))} in the three cases. Valued fund by fund at
{esc(pct(v['rate']))}, with no fund above its NAV, on {esc(day(roll['pricing_date']))} the funds are worth {esc(pct(v['value']))} of their
{esc(ref_md)} NAV, {esc(bn(v['value_dollars']))}.
A buyer paying that earns {esc(pct(v['irr_by_scenario']['recent']))} ({esc(mult(v['moic_by_scenario']['recent']))}),
{esc(pct(v['irr_by_scenario']['base']))} ({esc(mult(v['moic_by_scenario']['base']))}) or
{esc(pct(v['irr_by_scenario']['upside']))} ({esc(mult(v['moic_by_scenario']['upside']))}).</p>""")
    grid = r.grid
    price_axis = sorted(grid["price"].unique())
    out.append(charts.line_chart(
        "grid", "The buyer's IRR at each price", f"Percent a year, by price paid as a share of {ref_md} NAV.",
        price_axis, [f"{p * 100:g}%" for p in price_axis],
        [{"name": SCENARIO_NAMES[k], "y": list(grid[grid["scenario"] == k].sort_values("price")["irr"]), "slot": i + 1}
         for i, k in enumerate(("recent", "base", "upside"))],
        lambda x: pct(x, 1), "Price", x_numeric=price_axis, tick_every=2,
        refs=[{"axis": "x", "value": v["value"], "label": f"Market value {pct(v['value'])}"},
              {"axis": "y", "value": holder["assumed_return"], "label": f"WSIB assumed {pct(holder['assumed_return'], 2)}"}]))
    sens = r.sensitivities
    out.append('<div class="card"><h3>What moves the value</h3>' + table(
        ["Change", "Value", "Change in points"], [(c, pct(b), points(ch, 1, True)) for c, b, ch in sens[["case", "value", "change"]].itertuples(index=False)]) +
        f'<p class="note">Value at the {esc(pct(v["rate"]))} rate in the {esc(SCENARIO_NAMES[sc].lower())} case, changing one input at a time.</p></div>')
    yearly = {k: v["yearly"][k] for k in SCENARIOS}
    years = list(range(0, 13))
    series = []
    for i, k in enumerate(("recent", "base", "upside")):
        cum = [-v["value_dollars"]] + list(yearly[k]["cumulative"].iloc[:12])
        series.append({"name": SCENARIO_NAMES[k], "y": [c / 1e9 for c in cum], "slot": i + 1})
    out.append(charts.line_chart(
        "cash", "A buyer's cumulative cash at market value", "Billions of dollars: the price, then distributions less calls, by year.",
        years, [str(y) for y in years], series, lambda x: f"{'-' if x < 0 else ''}${abs(x):,.1f}bn", "Years after buying",
        refs=[{"axis": "y", "value": 0.0, "label": "Price repaid"}],
        note=f"Payback in {years_text(v['payback']['base'])} years at the long-run pace, {years_text(v['payback']['recent'])} at the recent pace."))

    # 5. WSIB
    out.append("<h2>5. Value to WSIB</h2>")
    hv = holder["hold_value"]
    rows = [(SCENARIO_NAMES[k], pct(hv[k]), points(hv[k] - v["value"], 1, True), bn((hv[k] - v["value"]) * v["nav_ref"]))
            for k in ("recent", "base", "upside")]
    out.append(f"""<p>WSIB values its pension liabilities at a {esc(pct(holder['assumed_return'], 2))} assumed return. These are the
same projected cash flows discounted at that rate instead of at a secondary buyer's higher one.</p>""")
    out.append('<div class="card">' + table(["Growth case", "Value to WSIB", "Less the market value (points)", "In dollars"], rows) + '</div>')
    recent_gap = hv['recent'] - v['value']
    out.append(f"""<p>At the long-run pace the funds are worth {esc(points(hv['base'] - v['value']))} points of NAV more to WSIB than
the market pays, about {esc(bn((hv['base'] - v['value']) * v['nav_ref']))}: the price of liquidity on WSIB's buyout book. At the recent
pace they are worth {esc(pct(hv['recent']))} to WSIB, {esc(points(abs(recent_gap)))} points {'more' if recent_gap > 0 else 'less'} than the
market pays. The gap turns on which pace WSIB expects.</p>""")

    # 6. Backtest
    out.append("<h2>6. Did market prices predict the returns that followed?</h2>")
    bt = r.backtests
    out.append(charts.bar_chart(
        "backtest", f"WSIB's buyout funds at each market price, and the returns that followed to {month_year(roll['reference_date'])}",
        f"IRR, percent a year. Implied: the market-implied IRR at the time ({SCENARIO_NAMES[sc].lower()} case). Realized: WSIB's reported cash flows.",
        [f"{short_q(x)} at {pct(p, 0)}" for x, p in zip(bt["bought"], bt["market_price"])],
        [{"name": "Implied by the price", "y": list(bt["expected_irr"]), "slot": 1},
         {"name": "Realized, rest valued at NAV", "y": list(bt["irr_at_nav"]), "slot": 2},
         {"name": f"Realized, rest at the {rates['period']} price", "y": list(bt["irr_at_market"]), "slot": 3}],
        lambda x: pct(x, 1), "Date and market price", value_labels=False))
    rows = [(short_q(x["bought"]), pct(x["price_paid"], 0), x["funds"], bn(x["nav_bought"]), pct(x["expected_irr"]),
             pct(x["irr_at_nav"]), mult(x["moic_at_nav"]), pct(x["irr_at_market"]), mult(x["moic_at_market"]))
            for _, x in bt.iterrows()]
    out.append('<div class="card">' + table(["Date", "Price", "Funds", "NAV", "Implied IRR", "Realized, at NAV", "MOIC",
                                             f"Realized, at {rates['period']} price", "MOIC"], rows) +
               '<p class="note">Each fund is valued at the market rate of the date, with no fund above its NAV, so the funds together cost '
               'exactly the Jefferies average. Realized: that price, then the distributions less calls WSIB reported, with what was left in '
               f'{esc(month_year(roll["reference_date"]))} valued at reported NAV, or at its value at the {esc(rates["period"])} market price.</p></div>')
    first = bt.iloc[0]
    out.append(f"""<p>At the {esc(month_year(first['bought']))} market price of {esc(pct(first['market_price'], 0))}, WSIB's buyout funds were
priced for {esc(pct(first['expected_irr']))} a year at the long-run pace. Against that price, the cash flows that followed returned
{esc(pct(first['irr_at_nav']))} with what was left valued at NAV, and {esc(pct(first['irr_at_market']))} with it valued at the
{esc(rates['period'])} market price. NAV grew {esc(pct(r.levels['recent'], 1))} a year over the panel, slower than the long-run pace, and
{count_words(first['years'])} years leave little time to earn back a discount taken again at the end.</p>""")

    # 7. Forecast check
    fc = r.forecast
    out.append("<h2>7. Does the cash flow model forecast?</h2>")
    t = fc["table"]
    qs = list(t.index)
    out.append(charts.line_chart(
        "forecast", "Distributions from WSIB's buyout funds: forecast and actual",
        f"Billions of dollars, cumulative from {day(fc['split'])}. Rates estimated on the reports up to that date only.",
        list(range(len(qs))), [short_q(q) for q in qs],
        [{"name": "Actual", "y": list(t["actual_distributions"] / 1e9), "slot": 1, "markers": "all"},
         {"name": "Model by age", "y": list(t["model_distributions"] / 1e9), "slot": 2},
         {"name": "One rate for all ages", "y": list(t["flat_distributions"] / 1e9), "slot": 3}],
        lambda x: f"${x:,.1f}bn", "Quarter", y_min=0.0, end_labels=False, fmt_table=lambda x: f"${x:,.2f}bn"))
    e = fc["errors"]
    out.append(f"""<p>Estimated on the reports to {esc(day(fc['split']))} and run forward on the {fc['funds']} buyout funds held
then, the model's cumulative distributions to {esc(day(fc['end']))} came in {esc(pct(abs(e['model']['distributions_error']), 0))}
{'below' if e['model']['distributions_error'] < 0 else 'above'} what WSIB reported, calls {esc(pct(abs(e['model']['calls_error']), 0))}
{'below' if e['model']['calls_error'] < 0 else 'above'}, and ending NAV {esc(pct(abs(e['model']['nav_error']), 0))}
{'below' if e['model']['nav_error'] < 0 else 'above'}. With one rate for all ages the misses were
{esc(pct(abs(e['flat']['distributions_error']), 0))}, {esc(pct(abs(e['flat']['calls_error']), 0))} and
{esc(pct(abs(e['flat']['nav_error']), 0))}.</p>""")

    # 8. Live
    out.append("<h2>8. From the report date to today</h2>")
    reg, reg1 = r.regression, r.regression_lagged
    out.append(f"""<p>Secondary prices are struck on the last reported NAVs and moved for what public markets have done since.
Calls and distributions after the report date pass through to the buyer in the price. A regression of the pooled buyout NAV
return on the S&amp;P 500's return in the same quarter, over {reg['quarters']} quarters, gives a beta of {reg['beta']:.2f} (standard
error {reg['se_betas'][0]:.2f}), with R-squared {reg['r2']:.2f}. WSIB's report says its values lag by a quarter, but adding the prior
quarter's return does not help: its beta is {reg1['betas'][1]:.2f} (standard error {reg1['se_betas'][1]:.2f}). So NAV moves with
the market in the same quarter.</p>
<p>From {esc(day(roll['reference_date']))} to {esc(day(roll['pricing_date']))} the S&amp;P 500 returned {esc(pct(roll['sp500_since'], 1, True))},
so the {esc(ref_md)} NAVs are moved by {esc(pct(roll['factor'] - 1, 2, True))} ({reg['beta']:.2f} times the index return).</p>""")
    if r.daily is not None and len(r.daily):
        dd = r.daily
        out.append(charts.line_chart(
            "daily", "Secondary market value of the funds, each trading day",
            f"Billions of dollars, at the {pct(v['rate'])} rate, from {day(roll['reference_date'])} to {day(roll['pricing_date'])}.",
            list(range(len(dd))), [f"{x:%b} {x.day}" for x in dd.index],
            [{"name": "Value", "y": list(dd["value_dollars"] / 1e9), "slot": 1}], lambda x: f"${x:,.1f}bn", "Date",
            tick_every=max(1, len(dd) // 6), end_labels=True, fmt_table=lambda x: f"${x:,.2f}bn"))

    # 9. Method
    out.append("<h2>9. Data, method and limits</h2><ul>")
    out.append(f"<li>WSIB, Private Equity Portfolio Overview by Strategy, {asof['wsib_reports']} quarterly reports. Every strategy subtotal is checked against the parsed rows. {len(r.links)} renamed funds are linked across reports, and WSIB's own secondary purchases are left out of the estimates.</li>")
    out.append(f"<li>Jefferies, Global Secondary Market Review, {month_year(report_dates.min())} to {month_year(report_dates.max())}: average LP prices by strategy, buyout prices by fund age for 2023 and 2024, and deferral figures. Each is listed with its page in data/market/jefferies.csv.</li>")
    out.append(f"<li>WSIB, Quarterly Report, {esc(context_day)}: the fund's allocation and the private equity program's 10-year return and benchmark. Office of the State Actuary: the {assumed} assumed return set by ESSB 5357 (2025).</li>")
    out.append("<li>FRED: S&amp;P 500 and the 10-year Treasury yield, to the last close. The repository keeps only S&amp;P 500 returns.</li>")
    out.append(f"<li>Cash flows fall at quarter ends; rates are annual and effective; values are a share of the {esc(day(roll['reference_date']))} NAV. No fund is valued above its NAV. Whatever NAV is left after 15 years is paid out at NAV.</li>")
    out.append("<li>Left out: company-by-company work on the largest funds, a buyer's fees and leverage, currency, calls and distributions since the report date (in a secondary trade the price is adjusted for them at closing), and taxes. Standard errors treat fund-quarters as independent, which understates them.</li>")
    out.append("</ul>")
    out.append('<footer>Sanjay Nair, CFA · <a href="https://sswnair.github.io">sswnair.github.io</a></footer>')

    body = "\n".join(out)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>WSIB's buyout funds at secondary market prices</title><style>{CSS}</style></head>"
            f"<body><main>{body}</main><script>{charts.SCRIPT}</script></body></html>")


def write_outputs(r: Results, out: pathlib.Path) -> pathlib.Path:
    out.mkdir(parents=True, exist_ok=True)
    funds = r.valuation["funds"][["fund", "strategy", "vintage", "age", "age_bucket", "nav", "unfunded", "committed",
                                  "nav_pricing", "reference_price", "price", "value"]]
    funds.to_csv(out / "funds.csv", index=False, float_format="%.6g")
    r.by_age.to_csv(out / "by_age.csv", float_format="%.6g")
    r.by_vintage.to_csv(out / "by_vintage.csv", float_format="%.6g")
    r.profile_table.to_csv(out / "profile.csv", index=False, float_format="%.6g")
    r.grid.to_csv(out / "returns_grid.csv", index=False, float_format="%.6g")
    r.sensitivities.to_csv(out / "sensitivities.csv", index=False, float_format="%.6g")
    r.history.to_csv(out / "implied_history.csv", index=False, float_format="%.6g")
    pd.concat({k: pd.concat({"model": c["shaped"]["table"], "one_growth_rate": c["constant"]["table"]}) for k, c in r.age_checks.items()}
              ).to_csv(out / "age_check.csv", float_format="%.6g")
    r.backtests.to_csv(out / "backtest.csv", index=False, float_format="%.6g")
    r.forecast["table"].to_csv(out / "forecast_check.csv", float_format="%.6g")
    if r.daily is not None:
        r.daily.to_csv(out / "daily.csv", float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(headline(r), indent=2, default=str))
    path = out / "report.html"
    path.write_text(render(r))
    return path
