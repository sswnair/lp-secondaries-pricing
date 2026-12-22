"""Present values, IRRs and prices for secondary purchases. Pure functions.

Conventions
    Rates are annual and effective. A cash flow at the end of quarter q (q = 1,
    2, ...) is t = q / 4 years from the pricing date and is discounted by
    (1 + r)^-t. A price is a fraction of NAV: 0.91 is 91% of NAV. The buyer
    pays the price at t = 0, then pays the fund's capital calls and receives
    its distributions. Signs follow the buyer: money out is negative.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from .cashflows import Projection

RATE_LOW, RATE_HIGH = -0.95, 10.0


def years(quarters: int) -> np.ndarray:
    """Times of the quarter-end flows in years: 0.25, 0.5, ..., quarters / 4."""
    return np.arange(1, quarters + 1) / 4


def present_value(net, rate: float, t=None) -> np.ndarray:
    """Present value of flows along the last axis:

        PV = sum_q net_q (1 + rate)^-t_q

    `net` is distributions less calls (dollars); t defaults to quarter ends."""
    net = np.asarray(net, dtype=float)
    t = years(net.shape[-1]) if t is None else np.asarray(t, dtype=float)
    return np.sum(net * (1.0 + rate) ** (-t), axis=-1)


def fund_values(projection: Projection, rate: float, cap: float | None = None) -> np.ndarray:
    """Each fund's value in dollars: the present value of its net flows,

        V_i = min(PV_i, cap x NAV_i(0))   with a cap,   V_i = PV_i   without.

    The cap reflects how the market prices young funds: buyers rarely pay
    more than NAV (Jefferies, Global Secondary Market Review, July 2023, p. 6:
    less than 1% of funds priced above 100% of NAV)."""
    pv = present_value(projection.net, rate)
    if cap is not None:
        pv = np.minimum(pv, cap * projection.nav[:, 0])
    return pv


def price(projection: Projection, rate: float, cap: float | None = None) -> float:
    """Value of a portfolio as a fraction of its starting NAV, at a discount rate:

        price = sum_i V_i / sum_i NAV_i(0)

    Larger funds weigh more, as when a portfolio is priced as one. NaN if the NAV is zero."""
    nav0 = projection.nav[:, 0].sum()
    if nav0 <= 0:
        return math.nan
    return float(fund_values(projection, rate, cap).sum() / nav0)


def fund_prices(projection: Projection, rate: float, cap: float | None = None) -> np.ndarray:
    """Each fund's value as a fraction of its own starting NAV (NaN for a fund
    with no NAV)."""
    nav0 = projection.nav[:, 0]
    pv = fund_values(projection, rate, cap)
    return np.divide(pv, nav0, out=np.full_like(pv, np.nan), where=nav0 > 0)


def _bracket(f, lo: float = RATE_LOW, hi: float = RATE_HIGH, points: int = 400):
    grid = np.concatenate([np.linspace(lo, 1.0, points), np.linspace(1.0, hi, points // 4)[1:]])
    values = np.array([f(x) for x in grid])
    ok = np.isfinite(values)
    for i in range(len(grid) - 1):
        if ok[i] and ok[i + 1] and np.sign(values[i]) != np.sign(values[i + 1]):
            return grid[i], grid[i + 1]
        if ok[i] and values[i] == 0:
            return grid[i], grid[i]
    return None


def implied_rate(projection: Projection, target_price: float, cap: float | None = None) -> float:
    """The discount rate at which the portfolio is worth `target_price` of NAV:
    solve price(r) = target_price for r with Brent's method. Without a cap this
    is the IRR a buyer earns by paying that price if the flows come in as
    projected. NaN if no rate between -95% and 1,000% gives that price."""
    f = lambda r: price(projection, r, cap) - target_price  # noqa: E731
    bracket = _bracket(f)
    if bracket is None:
        return math.nan
    lo, hi = bracket
    return float(lo) if lo == hi else float(brentq(f, lo, hi, xtol=1e-10))


def irr(amounts, t) -> float:
    """Internal rate of return: the r that solves sum_i a_i (1 + r)^-t_i = 0,
    with t in years. NaN when the flows do not change sign or no root lies
    between -95% and 1,000%."""
    a = np.asarray(amounts, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(a) != len(t) or len(a) == 0 or not (np.any(a > 0) and np.any(a < 0)):
        return math.nan
    f = lambda r: float(np.sum(a * (1.0 + r) ** (-t)))  # noqa: E731
    bracket = _bracket(f)
    if bracket is None:
        return math.nan
    lo, hi = bracket
    return float(lo) if lo == hi else float(brentq(f, lo, hi, xtol=1e-12))


def moic(amounts) -> float:
    """Multiple on invested capital: money received over money paid,
    sum of positive amounts / -sum of negative amounts. NaN if nothing is paid."""
    a = np.asarray(amounts, dtype=float)
    paid = -a[a < 0].sum()
    return float(a[a > 0].sum() / paid) if paid > 0 else math.nan


def buyer_flows(price_paid: float, net) -> tuple[np.ndarray, np.ndarray]:
    """The buyer's amounts and times: the price at t = 0, then the fund's net
    flows at each quarter end."""
    net = np.asarray(net, dtype=float).ravel()
    return np.concatenate([[-price_paid], net]), np.concatenate([[0.0], years(len(net))])


def deferred_headline(cash_price: float, fraction: float, years_deferred: float, rate: float) -> float:
    """Headline price with part of it paid later, worth the same to the buyer
    as `cash_price` paid at closing:

        headline = cash_price / (1 - f + f (1 + r)^-T)

    f is the fraction deferred, T the years until it is paid and r the
    buyer's discount rate, so the buyer's IRR is unchanged. Jefferies,
    Global Secondary Market Review, January 2025, p. 6: deferrals were used in
    20% of LP deals in 2024 and lifted prices by about 4 points on average."""
    if not 0 <= fraction <= 1:
        raise ValueError("the deferred fraction must be between 0 and 1")
    return cash_price / (1 - fraction + fraction * (1 + rate) ** (-years_deferred))


def deferred_fraction_for_uplift(cash_price: float, uplift: float, years_deferred: float, rate: float) -> float:
    """The fraction of the price that, paid T years late, lifts the headline by
    `uplift` at the buyer's rate r: deferred_headline solved for f.

        f = (1 - P / (P + u)) / (1 - (1 + r)^-T)

    NaN if no fraction between 0 and 1 gives that uplift."""
    if cash_price <= 0 or years_deferred <= 0 or rate <= 0:
        return math.nan
    f = (1 - cash_price / (cash_price + uplift)) / (1 - (1 + rate) ** (-years_deferred))
    return float(f) if 0 <= f <= 1 else math.nan


def market_adjustment(beta: float, market_return: float) -> float:
    """NAV at the pricing date as a multiple of the reference-date NAV:

        factor = 1 + beta * R

    R is the index return since the reference date and beta the response of
    NAV to the index from profiles.market_regression. Secondary prices are
    struck on the reference-date NAV and moved for what public markets have
    done since; calls and distributions after the reference date pass
    through to the buyer in the price, so the cash flow projection still
    starts at the reference date."""
    return 1.0 + beta * market_return
