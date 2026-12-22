"""WSIB's fund interests on a date, the funds being valued, and the numbers a
secondary buyer looks at: size, concentration, returns at a price, and the
cash it gets back over time.

Conventions follow pricing.py: prices are fractions of the reference-date NAV
and dollars are US dollars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .market import age_label, vintage_age
from .pricing import buyer_flows, irr, moic


def holdings_at(panel: pd.DataFrame, quarter, group: str = "buyout", min_nav: float = 1e6,
                include_secondary: bool = False) -> pd.DataFrame:
    """The interests of one strategy group in the report for `quarter` with at
    least `min_nav` dollars of NAV, with each fund's age (years since its
    initial investment), vintage, vintage age and Jefferies age bucket.
    Needs a panel from wsib.link_funds."""
    quarter = pd.Timestamp(quarter)
    h = panel[(panel["quarter"] == quarter) & (panel["group"] == group) & (panel["nav"] >= min_nav)].copy()
    if not include_secondary:
        h = h[~h["secondary_purchase"]]
    h = h[h["initial_date"].notna()]
    h["age"] = (quarter - h["initial_date"]).dt.days / 365.25
    h["vintage"] = h["initial_date"].dt.year
    h["vintage_age"] = vintage_age(quarter, h["initial_date"])
    h["age_bucket"] = age_label(h["vintage_age"])
    h["unfunded"] = h["unfunded"].clip(lower=0.0)
    return h.sort_values("nav", ascending=False).reset_index(drop=True)


def select(holdings: pd.DataFrame, vintages: tuple[int, int] | None = None, min_nav: float = 0.0,
           strategies: list[str] | None = None) -> pd.DataFrame:
    """The interests with vintages between the two years (inclusive), at least
    `min_nav` of NAV, and optionally only some WSIB strategies."""
    s = holdings
    if vintages is not None:
        s = s[(s["vintage"] >= vintages[0]) & (s["vintage"] <= vintages[1])]
    if strategies:
        s = s[s["strategy"].isin(strategies)]
    s = s[s["nav"] >= min_nav]
    if s.empty:
        raise ValueError("no interests match the vintages and minimum NAV given")
    return s.reset_index(drop=True)


def summary(funds: pd.DataFrame) -> dict:
    """Size and shape of a set of interests: funds, NAV, unfunded, the share of
    NAV in the ten largest, the largest single interest, and NAV-weighted age."""
    nav = funds["nav"].to_numpy(dtype=float)
    total = nav.sum()
    return {
        "funds": int(len(funds)), "nav": float(total), "unfunded": float(funds["unfunded"].sum()),
        "committed": float(funds["committed"].sum()), "top10_share": float(np.sort(nav)[::-1][:10].sum() / total),
        "largest_share": float(nav.max() / total), "largest_fund": funds.loc[funds["nav"].idxmax(), "fund"],
        "weighted_age": float(np.sum(nav * funds["age"]) / total),
        "vintage_from": int(funds["vintage"].min()), "vintage_to": int(funds["vintage"].max()),
    }


def returns_at_price(price: float, nav_ref: float, net_total) -> dict:
    """The buyer's IRR and MOIC when it pays `price` x the reference NAV at
    the pricing date and then receives the funds' projected net flows."""
    amounts, t = buyer_flows(price * nav_ref, net_total)
    return {"irr": irr(amounts, t), "moic": moic(amounts)}


def yearly_flows(projection_total, price_paid: float = 0.0) -> pd.DataFrame:
    """A one-row projection summed by year: calls, distributions, net, and the
    buyer's cumulative cash position after paying `price_paid` at the start."""
    calls = projection_total.calls.ravel()
    dists = projection_total.dists.ravel()
    years = np.arange(len(calls)) // 4 + 1
    table = pd.DataFrame({"year": years, "calls": calls, "distributions": dists}).groupby("year").sum()
    table["net"] = table["distributions"] - table["calls"]
    table["cumulative"] = table["net"].cumsum() - price_paid
    return table


def payback_years(projection_total, price_paid: float) -> float:
    """Years until the buyer's cumulative net cash, after the price, turns
    positive, counted in quarters (NaN if it never does in the horizon)."""
    cum = np.cumsum(projection_total.net.ravel()) - price_paid
    hit = np.nonzero(cum >= 0)[0]
    return float((hit[0] + 1) / 4) if len(hit) else float("nan")
