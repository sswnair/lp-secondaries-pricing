"""One run: estimate the cash flow model on WSIB's panel, calibrate it to
Jefferies' secondary prices, value WSIB's buyout funds at those prices on the
pricing date, and run the checks.

Scenarios set the level of NAV growth for the funds (profiles.level_shift);
the shape by age always comes from the panel.

    recent   the pooled growth of WSIB's buyout NAV over the panel's quarters
    base     the WSIB private equity program's 10-year return
    upside   the program's 10-year benchmark (MSCI ACWI IMI lagged + 300 bp)
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import backtest, deal, market, profiles, wsib
from .cashflows import Projection, project
from .data import Dataset
from .market import BUCKET_LABELS, CAP
from .pricing import deferred_fraction_for_uplift, fund_prices, fund_values, market_adjustment, price

SCENARIOS = ("recent", "base", "upside")
GRID_PRICES = tuple(np.round(np.arange(0.70, 1.0001, 0.025), 3))


@dataclasses.dataclass
class Options:
    vintages: tuple[int, int] | None = None
    min_nav: float = 1e6
    rate: float | None = None
    scenario: str = "base"
    lags: int = 0
    backtest_starts: tuple[str, ...] = ("2023-06-30", "2023-12-31", "2024-06-30")
    forecast_split: str = "2024-09-30"


@dataclasses.dataclass
class Results:
    options: Options
    dataset: Dataset
    panel: pd.DataFrame
    links: pd.DataFrame
    flows: pd.DataFrame
    profile: profiles.Profile
    profile_table: pd.DataFrame
    growth_fit: dict
    nav_returns: pd.Series
    regression: dict
    regression_lagged: dict
    levels: dict
    shifts: dict
    scenario_profiles: dict
    book: pd.DataFrame
    market_rates: dict
    history: pd.DataFrame
    age_checks: dict
    deferral_check: dict
    portfolio: pd.DataFrame
    portfolio_summary: dict
    by_age: pd.DataFrame
    by_vintage: pd.DataFrame
    roll: dict
    valuation: dict
    grid: pd.DataFrame
    sensitivities: pd.DataFrame
    holder: dict
    backtests: pd.DataFrame
    forecast: dict
    daily: pd.DataFrame | None
    projections: dict
    as_of: dict


def project_holdings(h: pd.DataFrame, prof: profiles.Profile, nav=None, dist_scale: float = 1.0) -> Projection:
    return project(h["nav"] if nav is None else nav, h["unfunded"], h["age"], prof, dist_scale=dist_scale)


def realized_level(nav_returns: pd.Series) -> float:
    """Annual growth of the pooled buyout NAV over the panel: the geometric
    mean of the quarterly returns, compounded to a year."""
    r = nav_returns.dropna()
    return float(np.prod(1 + r) ** (4 / len(r)) - 1)


def implied_history(panel, jefferies, prof, dgs10_by_quarter) -> pd.DataFrame:
    """The market-implied rate at each half-year end with a Jefferies buyout
    price, priced on WSIB's buyout funds at that date. Before the panel starts
    (2022) the first report stands in and the row is marked."""
    first = panel["quarter"].min()
    last = panel["quarter"].max()
    rows = []
    for p in market.half_year_points(jefferies, "buyout").itertuples():
        when = pd.Timestamp(p.as_of)
        if when > last:
            continue
        on = max(when, first)
        h = deal.holdings_at(panel, on)
        rate = market.calibrate(project_holdings(h, prof), p.value)
        rows.append({"as_of": when, "period": p.period, "market_price": p.value, "holdings_from": on,
                     "proxy": on != when, "rate": rate, "dgs10": dgs10_by_quarter.get(when, np.nan) / 100})
    out = pd.DataFrame(rows)
    out["spread"] = out["rate"] - out["dgs10"]
    return out


def group_values(funds: pd.DataFrame, key: str, order=None) -> pd.DataFrame:
    """Funds, NAV, unfunded and value at market rates for each group of funds,
    with the value as a share of the group's reference-date NAV."""
    g = funds.groupby(key).agg(funds=("fund", "size"), nav=("nav", "sum"), unfunded=("unfunded", "sum"), value=("value", "sum"))
    g["price"] = g["value"] / g["nav"]
    return g.reindex(order).dropna(how="all") if order is not None else g


def run(ds: Dataset, options: Options | None = None) -> Results:
    o = options or Options()
    if o.scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    panel, links = wsib.link_funds(ds.panel)
    flows = wsib.quarterly_flows(panel)
    prof, table, line = profiles.estimate_profile(flows, "buyout")
    sample = profiles.estimation_sample(flows, "buyout")
    nav_returns = profiles.aggregate_returns(sample)
    index_returns = ds.market.quarterly["sp500_return"]
    reg = profiles.market_regression(nav_returns, index_returns, lags=o.lags)
    reg1 = profiles.market_regression(nav_returns, index_returns, lags=1)
    ref = ds.market.reference_date

    # WSIB's buyout book at the reference date sets each scenario's growth level.
    book = deal.holdings_at(panel, ref)
    levels = {"recent": realized_level(nav_returns), "base": ds.fact("pe_return_10y"), "upside": ds.fact("pe_benchmark_10y")}
    shifts = {k: profiles.level_shift(prof, v, book["nav"], book["age"]) for k, v in levels.items()}
    scen = {k: prof.shifted(s) for k, s in shifts.items()}

    # Market-implied rates: the latest Jefferies buyout price published for a
    # period ending on or before the pricing date, applied to the book at the
    # reference date.
    points = market.half_year_points(ds.jefferies, "buyout")
    latest = points[points["as_of"] <= ds.market.pricing_date].iloc[-1]
    book_proj = {k: project_holdings(book, p) for k, p in scen.items()}
    market_rates = {k: market.calibrate(book_proj[k], latest["value"]) for k in SCENARIOS}
    market_rates["value_rate"] = {k: market.calibrate(book_proj[k], latest["value"], CAP) for k in SCENARIOS}
    market_rates["price"] = float(latest["value"])
    market_rates["period"] = latest["period"]
    market_rates["as_of"] = pd.Timestamp(latest["as_of"])

    dgs10 = (ds.market.quarterly["dgs10"]).to_dict()
    history = implied_history(panel, ds.jefferies, scen[o.scenario], dgs10)

    # Does one rate reproduce Jefferies' prices by fund age? With the age shape
    # of growth from the panel, and with the same level of growth but no shape.
    age_checks = {}
    for period, when in (("FY 2023", "2023-12-31"), ("FY 2024", "2024-12-31")):
        h = deal.holdings_at(panel, when)
        avg = market.prices(ds.jefferies, "buyout")
        avg = float(avg.loc[avg["period"] == period, "value"].iloc[0])
        curve = market.age_curve(ds.jefferies, period)
        shaped = market.age_check(project_holdings(h, scen[o.scenario]), h["age_bucket"], avg, curve)
        g_level = float(np.sum(h["nav"] * scen[o.scenario].growth(h["age"])) / h["nav"].sum())
        flat = dataclasses.replace(scen[o.scenario], growth_intercept=g_level, growth_slope=0.0, growth_shift=0.0)
        constant = market.age_check(project_holdings(h, flat), h["age_bucket"], avg, curve)
        age_checks[period] = {"as_of": pd.Timestamp(when), "average": avg, "shaped": shaped, "constant": constant}

    # What Jefferies' average deferral uplift for 2024 means at that year's
    # implied rate: the share of the price paid a year (or two) late that is
    # worth that much to a buyer.
    jf = ds.jefferies
    uplift_row = jf[(jf["measure"] == "deferral_uplift")].sort_values("as_of").iloc[-1]
    up_period = uplift_row["period"]
    up_rate = age_checks[up_period]["shaped"]["irr"] if up_period in age_checks else market_rates[o.scenario]
    up_price = float(market.prices(jf, "buyout").set_index("period").loc[up_period, "value"])
    deferral_check = {"period": up_period, "uplift": float(uplift_row["value"]), "price": up_price, "rate": up_rate,
                      "fraction_1y": deferred_fraction_for_uplift(up_price, float(uplift_row["value"]), 1.0, up_rate),
                      "fraction_2y": deferred_fraction_for_uplift(up_price, float(uplift_row["value"]), 2.0, up_rate)}

    # The funds valued: WSIB's whole buyout book, or the vintages asked for.
    portfolio = book if o.vintages is None else deal.select(book, o.vintages, o.min_nav)
    factor = market_adjustment(reg["beta"], ds.market.sp500_since)
    roll = {"reference_date": ref, "pricing_date": ds.market.pricing_date, "sp500_since": ds.market.sp500_since,
            "beta": reg["beta"], "factor": factor}
    nav_ref = float(portfolio["nav"].sum())
    nav_p = portfolio["nav"] * factor
    port_proj = {k: project_holdings(portfolio, p, nav=nav_p) for k, p in scen.items()}
    port_proj_ref = {k: project_holdings(portfolio, p) for k, p in scen.items()}
    rate = o.rate if o.rate is not None else market_rates["value_rate"][o.scenario]
    main = port_proj[o.scenario]
    pv = fund_values(main, rate, CAP)
    value = float(pv.sum() / nav_ref)
    funds = portfolio.assign(nav_pricing=nav_p.to_numpy(), value=pv, price=pv / portfolio["nav"].to_numpy(),
                             reference_price=fund_prices(port_proj_ref[o.scenario], rate, CAP))
    valuation = {"rate": rate, "rate_source": "given" if o.rate is not None else "market", "value": value,
                 "value_dollars": value * nav_ref, "value_at_reference": price(port_proj_ref[o.scenario], rate, CAP),
                 "nav_ref": nav_ref, "nav_pricing": float(nav_p.sum()), "funds": funds,
                 "irr_by_scenario": {k: deal.returns_at_price(value, nav_ref, port_proj[k].total().net)["irr"] for k in SCENARIOS},
                 "moic_by_scenario": {k: deal.returns_at_price(value, nav_ref, port_proj[k].total().net)["moic"] for k in SCENARIOS}}
    valuation["yearly"] = {k: deal.yearly_flows(port_proj[k].total(), value * nav_ref) for k in SCENARIOS}
    valuation["payback"] = {k: deal.payback_years(port_proj[k].total(), value * nav_ref) for k in SCENARIOS}
    by_age = group_values(funds, "age_bucket", list(BUCKET_LABELS))
    by_age["jefferies_2024"] = market.age_curve(ds.jefferies, "FY 2024").reindex(by_age.index)
    by_vintage = group_values(funds, "vintage").sort_index()

    grid = pd.DataFrame([{"scenario": k, "price": p, **deal.returns_at_price(p, nav_ref, port_proj[k].total().net)}
                         for k in SCENARIOS for p in GRID_PRICES])

    # Sensitivities of the value, one input at a time.
    def value_with(prof=scen[o.scenario], r=rate, f=factor, dist_scale=1.0):
        p = project_holdings(portfolio, prof, nav=portfolio["nav"] * f, dist_scale=dist_scale)
        return price(p, r, CAP) * float((portfolio["nav"] * f).sum()) / nav_ref
    shock_factor = market_adjustment(reg["beta"], (1 + ds.market.sp500_since) * 0.8 - 1)
    base_shift = shifts[o.scenario]
    sens = [
        ("Discount rate -2.5 points", value_with(r=rate - 0.025)), ("Discount rate +2.5 points", value_with(r=rate + 0.025)),
        ("NAV growth -2 points a year", value_with(prof=prof.shifted(base_shift - profiles.quarterly(0.02)))),
        ("NAV growth +2 points a year", value_with(prof=prof.shifted(base_shift + profiles.quarterly(0.02)))),
        ("Distributions 25% slower", value_with(dist_scale=0.75)), ("Distributions 25% faster", value_with(dist_scale=1.25)),
        ("S&P 500 20% lower", value_with(f=shock_factor)), ("No market adjustment", value_with(f=1.0)),
    ]
    sensitivities = pd.DataFrame([{"case": c, "value": v, "change": v - value} for c, v in sens])

    # WSIB's side: the same cash flows at its assumed return.
    assumed = ds.fact("assumed_return")
    hold = {k: price(port_proj[k], assumed) * float(nav_p.sum()) / nav_ref for k in SCENARIOS}
    holder = {"assumed_return": assumed, "hold_value": hold, "gap": {k: hold[k] - value for k in SCENARIOS},
              "pe_share": ds.fact("pe_share"), "pe_range": (ds.fact("pe_range_low"), ds.fact("pe_range_high")),
              "ctf": ds.fact("ctf_market_value"), "pe_value": ds.fact("pe_market_value")}

    # Market prices against what followed: WSIB's whole buyout book at the
    # market price of each date, on the cash flows WSIB then reported.
    bt_rows = []
    end_book = deal.holdings_at(panel, ref, min_nav=0.0)
    end_proj = project_holdings(end_book, scen[o.scenario])
    end_prices = pd.Series(fund_prices(end_proj, market_rates["value_rate"][o.scenario], CAP), index=end_book["fund_id"])
    by_date = points.set_index("as_of")
    for start in o.backtest_starts:
        start = pd.Timestamp(start)
        if start not in by_date.index or start >= ref:
            continue
        h = deal.holdings_at(panel, start)
        px = float(by_date.loc[start, "value"])
        proj = project_holdings(h, scen[o.scenario])
        r0 = market.calibrate(proj, px)
        buy = pd.Series(fund_prices(proj, market.calibrate(proj, px, CAP), CAP), index=h["fund_id"])
        at_nav = backtest.replay_purchase(panel, flows, h["fund_id"], start, ref, buy)
        at_mkt = backtest.replay_purchase(panel, flows, h["fund_id"], start, ref, buy, end_prices)
        bt_rows.append({"bought": start, "period": by_date.loc[start, "period"], "market_price": px, "price_paid": at_nav["price"],
                        "expected_irr": r0, "irr_at_nav": at_nav["irr"], "irr_at_market": at_mkt["irr"],
                        "moic_at_nav": at_nav["moic"], "moic_at_market": at_mkt["moic"], "funds": at_nav["funds"],
                        "nav_bought": at_nav["nav_bought"], "years": at_nav["years"]})
    backtests = pd.DataFrame(bt_rows)
    forecast = backtest.forecast_check(panel, flows, o.forecast_split, ref)

    daily = None
    if ds.market.daily is not None and len(ds.market.daily):
        rows = []
        for day, r in ds.market.daily.iterrows():
            f = market_adjustment(reg["beta"], r["sp500_since"])
            p = project_holdings(portfolio, scen[o.scenario], nav=portfolio["nav"] * f)
            v = price(p, rate, CAP) * float((portfolio["nav"] * f).sum()) / nav_ref
            rows.append({"date": day, "sp500_since": r["sp500_since"], "factor": f, "value": v, "value_dollars": v * nav_ref,
                         "dgs10": r["dgs10"]})
        daily = pd.DataFrame(rows).set_index("date")

    as_of = {"wsib_report": ref, "wsib_reports": int(panel["quarter"].nunique()), "jefferies": market_rates["period"],
             "jefferies_as_of": market_rates["as_of"], "market_data": ds.market.pricing_date, "market_source": ds.market.source,
             "wsib_quarterly_report": ds.context.loc[ds.context["measure"] == "pe_return_10y", "as_of"].iloc[0]}

    return Results(options=o, dataset=ds, panel=panel, links=links, flows=flows, profile=prof, profile_table=table,
                   growth_fit=line, nav_returns=nav_returns, regression=reg, regression_lagged=reg1, levels=levels,
                   shifts=shifts, scenario_profiles=scen, book=book, market_rates=market_rates, history=history,
                   age_checks=age_checks, deferral_check=deferral_check, portfolio=portfolio,
                   portfolio_summary=deal.summary(portfolio), by_age=by_age, by_vintage=by_vintage, roll=roll,
                   valuation=valuation, grid=grid, sensitivities=sensitivities, holder=holder, backtests=backtests,
                   forecast=forecast, daily=daily, projections={"portfolio": port_proj, "book": book_proj}, as_of=as_of)
