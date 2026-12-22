"""Two checks against what actually happened, on WSIB's own data.

1. A secondary purchase replayed: a buyer pays the market price of the day
   for WSIB's buyout interests, then receives the calls and distributions WSIB
   reported in the following quarters. What is left at the end is marked at
   NAV, or sold again at the latest market price.

2. The cash flow model out of sample: the rates are estimated on the reports
   up to a split date only, the funds are projected from there, and the
   projections are compared with the calls, distributions and NAVs WSIB
   reported afterwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cashflows import project
from .deal import holdings_at
from .pricing import irr, moic
from .profiles import AGE_EDGES, Profile, estimate_profile


def replay_purchase(panel: pd.DataFrame, flows: pd.DataFrame, fund_ids, buy_quarter, end_quarter,
                    buy_prices: pd.Series, end_prices: pd.Series | None = None) -> dict:
    """The buyer's realized cash flows and returns.

    At buy_quarter the buyer pays sum_i p_i NAV_i, with p_i from `buy_prices`
    (fraction of NAV, by fund_id). Each later quarter it receives the funds'
    distributions less their calls, as WSIB reported them. At end_quarter it
    holds NAV_i(end), valued at `end_prices` (fraction of NAV, by fund_id) or at
    NAV if none are given. Times are quarters / 4 years from buy_quarter."""
    buy_quarter, end_quarter = pd.Timestamp(buy_quarter), pd.Timestamp(end_quarter)
    ids = list(fund_ids)
    start = panel[(panel["quarter"] == buy_quarter) & panel["fund_id"].isin(ids)].set_index("fund_id")
    end = panel[(panel["quarter"] == end_quarter) & panel["fund_id"].isin(ids)].set_index("fund_id")
    if len(start) != len(ids):
        raise ValueError("every fund must be in the report for the purchase quarter")
    paid = float((buy_prices.reindex(start.index) * start["nav"]).sum())
    f = flows[flows["fund_id"].isin(ids) & (flows["quarter"] > buy_quarter) & (flows["quarter"] <= end_quarter)]
    quarters = pd.date_range(buy_quarter, end_quarter, freq="QE")[1:]
    net = (f["distribution"] - f["contribution"]).groupby(f["quarter"]).sum().reindex(quarters, fill_value=0.0)
    marks = end_prices.reindex(end.index).fillna(1.0) if end_prices is not None else pd.Series(1.0, index=end.index)
    terminal = float((marks * end["nav"].clip(lower=0)).sum())
    amounts = np.concatenate([[-paid], net.to_numpy(dtype=float)])
    amounts[-1] += terminal
    t = np.arange(len(amounts)) / 4
    return {"buy_quarter": buy_quarter, "end_quarter": end_quarter, "funds": len(ids), "nav_bought": float(start["nav"].sum()),
            "price": paid / float(start["nav"].sum()), "paid": paid, "distributions": float(f["distribution"].sum()),
            "calls": float(f["contribution"].sum()), "nav_end": float(end["nav"].clip(lower=0).sum()), "terminal": terminal,
            "irr": irr(amounts, t), "moic": moic(amounts), "years": float(t[-1])}


def flat_profile(profile: Profile, flows: pd.DataFrame) -> Profile:
    """A benchmark with no age effects: one contribution rate, one distribution
    rate and one growth rate for every fund, pooled over all fund-quarters."""
    u = flows[flows["prev_unfunded"] > 0]
    n = flows[flows["prev_nav"] > 0]
    b = flows[flows["base"] > 0]
    c = u["contribution"].sum() / u["prev_unfunded"].sum()
    d = n["distribution"].sum() / n["prev_nav"].sum()
    g = b["gain"].sum() / b["base"].sum()
    return Profile(edges=(0, np.inf), contribution=(float(c),), distribution=(float(d),), growth_intercept=float(g),
                   growth_slope=0.0, growth_cap=profile.growth_cap)


def forecast_check(panel: pd.DataFrame, flows: pd.DataFrame, split_quarter, end_quarter, group: str = "buyout",
                   min_nav: float = 1e6) -> dict:
    """Projects the buyout interests held at split_quarter with rates estimated
    only from reports up to split_quarter, and compares the cumulative calls,
    distributions and the final NAV with what WSIB reported. Also runs a flat
    benchmark with no age effects.

    Returns a quarterly table (cumulative predicted and actual) and a summary
    of the errors as a fraction of the actual amounts."""
    split_quarter, end_quarter = pd.Timestamp(split_quarter), pd.Timestamp(end_quarter)
    early = flows[flows["quarter"] <= split_quarter]
    profile, _, _ = estimate_profile(early, group, AGE_EDGES)
    from .profiles import estimation_sample
    flat = flat_profile(profile, estimation_sample(early, group))
    held = holdings_at(panel, split_quarter, group, min_nav=0.0)
    held = held[(held["nav"] >= min_nav) | (held["unfunded"] > 0)]
    quarters = pd.date_range(split_quarter, end_quarter, freq="QE")[1:]
    actual = flows[flows["fund_id"].isin(held["fund_id"]) & flows["quarter"].isin(quarters)]
    act = actual.groupby("quarter")[["contribution", "distribution"]].sum().reindex(quarters, fill_value=0.0).cumsum()
    nav_end = float(panel[(panel["quarter"] == end_quarter) & panel["fund_id"].isin(held["fund_id"])]["nav"].clip(lower=0).sum())
    rows, out = {}, {}
    for name, prof in (("model", profile), ("flat", flat)):
        p = project(held["nav"], held["unfunded"], held["age"], prof, quarters=len(quarters), liquidate=False)
        rows[name] = pd.DataFrame({"calls": p.calls.sum(axis=0).cumsum(), "distributions": p.dists.sum(axis=0).cumsum()},
                                  index=quarters)
        out[name] = {"calls_error": float(rows[name]["calls"].iloc[-1] / act["contribution"].iloc[-1] - 1),
                     "distributions_error": float(rows[name]["distributions"].iloc[-1] / act["distribution"].iloc[-1] - 1),
                     "nav_error": float(p.nav[:, -1].sum() / nav_end - 1)}
    table = pd.DataFrame({"actual_calls": act["contribution"], "actual_distributions": act["distribution"],
                          "model_calls": rows["model"]["calls"], "model_distributions": rows["model"]["distributions"],
                          "flat_calls": rows["flat"]["calls"], "flat_distributions": rows["flat"]["distributions"]})
    return {"split": split_quarter, "end": end_quarter, "funds": int(len(held)), "nav_start": float(held["nav"].sum()),
            "unfunded_start": float(held["unfunded"].sum()), "nav_end": nav_end, "table": table, "errors": out,
            "profile": profile}
