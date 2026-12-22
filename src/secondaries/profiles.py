"""How buyout funds call capital, distribute and grow with age, estimated from
WSIB's panel, and how their NAVs move with the S&P 500.

These are the inputs of the Takahashi-Alexander cash flow model in
cashflows.py. Each rate is pooled across funds, so large funds count for more
than small ones, which is what a buyer of a portfolio cares about.

    contribution rate   c(a) = sum C / sum U(t-1)   share of unfunded called in a quarter
    distribution rate   d(a) = sum D / sum NAV(t-1) share of NAV paid out in a quarter
    growth              g(a) = sum G / sum B        Modified Dietz, per quarter

Source for the model structure: Takahashi, D. and Alexander, S. (2002),
"Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management
28(2). Their model sets the rates by hand; here they are estimated from data.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

# Age buckets in years: one per year to ten, then 10-12, 12-15 and 15+.
AGE_EDGES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, math.inf)
GROWTH_CAP = 15.0
MIN_BASE = 1e6


def estimation_sample(flows: pd.DataFrame, group: str = "buyout") -> pd.DataFrame:
    """The fund-quarters used to estimate the profiles: one strategy group, and
    no interests WSIB bought on the secondary market, whose 'initial
    investment date' is the purchase date, not the fund's start."""
    return flows[(flows["group"] == group) & ~flows["secondary_purchase"]].copy()


def age_bucket(age, edges=AGE_EDGES) -> np.ndarray:
    """Index of the bucket [edges[i], edges[i+1]) that each age falls in.
    Ages below zero count as zero."""
    age = np.maximum(np.asarray(age, dtype=float), 0.0)
    return np.clip(np.searchsorted(np.asarray(edges[1:-1]), age, side="right"), 0, len(edges) - 2)


def pooled_rates(flows: pd.DataFrame, edges=AGE_EDGES) -> pd.DataFrame:
    """Contribution, distribution and growth rates per quarter for each age
    bucket, pooled across funds.

    A rate uses only the fund-quarters where its denominator is positive:
    unfunded for contributions, NAV for distributions, the Modified Dietz base
    for growth. Returns one row per bucket with the number of fund-quarters."""
    f = flows.copy()
    f["bucket"] = age_bucket(f["age"], edges)
    rows = []
    for i in range(len(edges) - 1):
        part = f[f["bucket"] == i]
        u = part[part["prev_unfunded"] > 0]
        n = part[part["prev_nav"] > 0]
        b = part[part["base"] > 0]
        rows.append({
            "bucket": i, "age_from": edges[i], "age_to": edges[i + 1], "observations": len(part),
            "contribution_rate": u["contribution"].sum() / u["prev_unfunded"].sum() if u["prev_unfunded"].sum() > 0 else np.nan,
            "distribution_rate": n["distribution"].sum() / n["prev_nav"].sum() if n["prev_nav"].sum() > 0 else np.nan,
            "growth": b["gain"].sum() / b["base"].sum() if b["base"].sum() > 0 else np.nan,
            "mean_age": part["age"].mean() if len(part) else np.nan,
            "base": b["base"].sum(),
        })
    return pd.DataFrame(rows)


def weighted_line(x, y, w) -> dict:
    """Weighted least squares fit of y = a + b x.

        b = sum w (x - xm)(y - ym) / sum w (x - xm)^2,  a = ym - b xm

    with xm and ym the weighted means. Standard errors treat the weights as
    relative (the residual variance is estimated from the data), and R^2 is the
    weighted share of variance explained."""
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, w))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[keep], y[keep], w[keep]
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError("need at least three points with different x")
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - xm) ** 2)
    slope = np.sum(w * (x - xm) * (y - ym)) / sxx
    intercept = ym - slope * xm
    resid = y - intercept - slope * x
    n = len(x)
    s2 = np.sum(w * resid ** 2) / (n - 2) / (np.sum(w) / n)
    wn = w / np.mean(w)
    sxx_n = np.sum(wn * (x - xm) ** 2)
    se_slope = math.sqrt(s2 / sxx_n)
    se_intercept = math.sqrt(s2 * (1 / np.sum(wn) + xm ** 2 / sxx_n))
    ss_tot = np.sum(w * (y - ym) ** 2)
    return {"intercept": float(intercept), "slope": float(slope), "se_intercept": se_intercept, "se_slope": se_slope,
            "r2": float(1 - np.sum(w * resid ** 2) / ss_tot) if ss_tot > 0 else np.nan, "n": n}


def growth_line(flows: pd.DataFrame, cap: float = GROWTH_CAP, min_base: float = MIN_BASE) -> dict:
    """Quarterly NAV growth as a straight line in fund age, capped at `cap` years:

        g(a) = alpha + beta * min(a, cap)

    fitted by weighted least squares on fund-quarters, each weighted by its
    Modified Dietz base, so the fit tracks dollars rather than fund counts.
    Fund-quarters with a base under `min_base` dollars are left out: a fund with
    a few thousand dollars left can show growth of plus or minus 100%."""
    f = flows[flows["base"] >= min_base]
    return weighted_line(np.minimum(f["age"], cap), f["growth"], f["base"]) | {"cap": cap, "min_base": min_base}


def aggregate_returns(flows: pd.DataFrame) -> pd.Series:
    """The pooled Modified Dietz return of all funds in each quarter,
    sum G / sum B, over fund-quarters with a positive base."""
    f = flows[flows["base"] > 0]
    sums = f.groupby("quarter")[["gain", "base"]].sum()
    return (sums["gain"] / sums["base"]).rename("nav_return")


def market_regression(nav_returns: pd.Series, index_returns: pd.Series, lags: int = 0) -> dict:
    """Ordinary least squares of quarterly NAV returns on the index return in
    the same quarter and `lags` quarters before:

        r_nav(t) = alpha + sum_k beta_k r_index(t - k) + e

    With lags this is Dimson's (1979) beta for prices that adjust slowly
    ("Risk Measurement when Shares are Subject to Infrequent Trading", Journal
    of Financial Economics 7(2)); the summed beta is the total response. Only
    quarters with every value present are used."""
    frame = pd.concat({"y": nav_returns, **{f"m{k}": index_returns.shift(k) for k in range(lags + 1)}}, axis=1, sort=True).dropna()
    if len(frame) < lags + 3:
        raise ValueError("not enough quarters for the regression")
    X = np.column_stack([np.ones(len(frame))] + [frame[f"m{k}"].to_numpy() for k in range(lags + 1)])
    y = frame["y"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"alpha": float(coef[0]), "betas": [float(b) for b in coef[1:]], "se_alpha": float(se[0]),
            "se_betas": [float(s) for s in se[1:]], "beta": float(sum(coef[1:])), "r2": float(1 - resid @ resid / ss_tot),
            "quarters": len(y), "first": frame.index.min(), "last": frame.index.max(), "lags": lags}


@dataclasses.dataclass(frozen=True)
class Profile:
    """The rates the cash flow model needs, by fund age in years.

    Contribution and distribution rates are per quarter, one per age bucket.
    Growth per quarter is intercept + slope * min(age, cap) + shift, where
    `shift` moves the whole line to set a scenario's growth level."""

    edges: tuple
    contribution: tuple
    distribution: tuple
    growth_intercept: float
    growth_slope: float
    growth_cap: float = GROWTH_CAP
    growth_shift: float = 0.0

    def call_rate(self, age) -> np.ndarray:
        return np.asarray(self.contribution)[age_bucket(age, self.edges)]

    def dist_rate(self, age) -> np.ndarray:
        return np.asarray(self.distribution)[age_bucket(age, self.edges)]

    def growth(self, age) -> np.ndarray:
        age = np.maximum(np.asarray(age, dtype=float), 0.0)
        return self.growth_intercept + self.growth_slope * np.minimum(age, self.growth_cap) + self.growth_shift

    def shifted(self, shift: float) -> "Profile":
        return dataclasses.replace(self, growth_shift=shift)


def fill_gaps(values) -> np.ndarray:
    """Rates for buckets with no data take the nearest older bucket's rate,
    then the nearest younger one's."""
    s = pd.Series(np.asarray(values, dtype=float))
    return s.bfill().ffill().fillna(0.0).to_numpy()


def estimate_profile(flows: pd.DataFrame, group: str = "buyout", edges=AGE_EDGES, cap: float = GROWTH_CAP) -> tuple[Profile, pd.DataFrame, dict]:
    """The profile of one strategy group, with the bucket table and the growth
    line behind it."""
    sample = estimation_sample(flows, group)
    table = pooled_rates(sample, edges)
    line = growth_line(sample, cap)
    profile = Profile(edges=tuple(edges), contribution=tuple(np.clip(fill_gaps(table["contribution_rate"]), 0.0, 1.0)),
                      distribution=tuple(np.clip(fill_gaps(table["distribution_rate"]), 0.0, 1.0)),
                      growth_intercept=line["intercept"], growth_slope=line["slope"], growth_cap=cap)
    return profile, table, line


def annual(rate_q: float) -> float:
    """A quarterly rate compounded to a year: (1 + r)^4 - 1."""
    return (1 + rate_q) ** 4 - 1


def quarterly(rate_a: float) -> float:
    """An annual rate as the quarterly rate that compounds to it: (1 + r)^(1/4) - 1."""
    return (1 + rate_a) ** 0.25 - 1


def level_shift(profile: Profile, target_annual: float, nav, age) -> float:
    """The shift that makes the NAV-weighted average quarterly growth of a
    portfolio, at its current ages, compound to `target_annual` a year.

        shift = (1 + target)^(1/4) - 1 - sum NAV_i g(a_i) / sum NAV_i
    """
    nav = np.asarray(nav, dtype=float)
    current = np.sum(nav * profile.shifted(0.0).growth(age)) / np.sum(nav)
    return quarterly(target_annual) - float(current)
