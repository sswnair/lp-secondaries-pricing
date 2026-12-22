"""Secondary market prices from Jefferies, and the discount rates they imply.

Jefferies' Global Secondary Market Review reports the average price of LP
portfolio sales as a percent of NAV, by strategy, twice a year, and for 2023
and 2024 the average buyout price by fund age. Fund age there is the years
since the fund's vintage, in five buckets: 0-3, 4-6, 7-9, 10-12 and 13+.

The market-implied IRR is the discount rate at which the model's value of a
buyout portfolio equals the market price: the return a buyer paying the market
price earns if the funds' cash flows come in as projected. Fund by fund, value
is split with each fund capped at its NAV, as buyers rarely pay more; the
rate that gives the market price with that cap is the valuation rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cashflows import Projection
from .pricing import fund_values, implied_rate, price

CAP = 1.0
AGE_BUCKETS = (("0-3", 0, 3), ("4-6", 4, 6), ("7-9", 7, 9), ("10-12", 10, 12), ("13+", 13, 10_000))
BUCKET_LABELS = tuple(label for label, _, _ in AGE_BUCKETS)


def vintage_age(as_of, initial_date) -> np.ndarray:
    """Years since the vintage, as Jefferies counts them: the year of the
    valuation less the year of the fund's first investment."""
    as_of = pd.Timestamp(as_of)
    dates = pd.to_datetime(pd.Series(initial_date))
    return (as_of.year - dates.dt.year).to_numpy()


def age_label(vintage_years) -> np.ndarray:
    """The Jefferies bucket of each vintage age ('0-3', ..., '13+')."""
    v = np.asarray(vintage_years)
    out = np.empty(len(v), dtype=object)
    for label, lo, hi in AGE_BUCKETS:
        out[(v >= lo) & (v <= hi)] = label
    out[v < 0] = "0-3"
    return out


def prices(jefferies: pd.DataFrame, strategy: str = "buyout", age: str = "all") -> pd.DataFrame:
    """Jefferies' price points for one strategy and age bucket, oldest first."""
    sel = jefferies[(jefferies["measure"] == "price") & (jefferies["strategy"] == strategy) & (jefferies["age_bucket"] == age)]
    return sel.sort_values(["as_of", "period"]).reset_index(drop=True)


def half_year_points(jefferies: pd.DataFrame, strategy: str = "buyout") -> pd.DataFrame:
    """One market price per half-year end. Where Jefferies gives a half-year
    figure it is used; for a year end with only a full-year figure (2024 and
    2025), the full-year figure stands in for the second half."""
    p = prices(jefferies, strategy)
    p = p.assign(kind=np.where(p["period"].str.startswith("FY"), 1, 0))
    best = p.sort_values(["as_of", "kind"]).groupby("as_of").head(1)
    return best.drop(columns="kind").reset_index(drop=True)


def age_curve(jefferies: pd.DataFrame, period: str, strategy: str = "buyout") -> pd.Series:
    """Jefferies' price by fund age for one period, in bucket order."""
    sel = jefferies[(jefferies["measure"] == "price") & (jefferies["strategy"] == strategy) & (jefferies["period"] == period)
                    & (jefferies["age_bucket"] != "all")]
    if sel.empty:
        raise KeyError(f"no age curve for {strategy} in {period}")
    return sel.set_index("age_bucket")["value"].reindex(BUCKET_LABELS)


def calibrate(projection: Projection, market_price: float, cap: float | None = None) -> float:
    """The rate at which the portfolio is worth the market price
    (pricing.implied_rate): the buyer's IRR without a cap, the valuation rate
    with one."""
    return implied_rate(projection, market_price, cap)


def bucket_prices(projection: Projection, labels, rate: float, cap: float | None = CAP) -> pd.DataFrame:
    """Model value by age bucket as a fraction of the bucket's NAV, with each
    bucket's fund count and NAV."""
    labels = np.asarray(labels)
    values = fund_values(projection, rate, cap)
    nav0 = projection.nav[:, 0]
    rows = []
    for label in BUCKET_LABELS:
        m = labels == label
        rows.append({"age_bucket": label, "funds": int(m.sum()), "nav": float(nav0[m].sum()),
                     "model": float(values[m].sum() / nav0[m].sum()) if nav0[m].sum() > 0 else np.nan})
    return pd.DataFrame(rows).set_index("age_bucket")


def age_check(projection: Projection, labels, market_average: float, market_by_age: pd.Series, cap: float | None = CAP) -> dict:
    """Calibrates the valuation rate to the market's average price, then
    compares the model's price in each age bucket with the market's. Returns
    the rate, the buyer's IRR at the market price (no cap), the table and the
    root mean squared gap in price points."""
    rate = calibrate(projection, market_average, cap)
    table = bucket_prices(projection, labels, rate, cap)
    table["market"] = market_by_age.reindex(table.index)
    table["gap"] = table["model"] - table["market"]
    rmse = float(np.sqrt(np.nanmean(table["gap"] ** 2)))
    return {"rate": rate, "irr": calibrate(projection, market_average), "table": table, "rmse": rmse,
            "portfolio_price": price(projection, rate, cap)}
