"""Quarterly cash flow projections for fund interests, in the structure of the
Takahashi-Alexander (Yale) model with rates estimated from WSIB's funds.

For a fund with NAV N, unfunded commitment U and age a (years) at the start of
quarter q:

    C = c(a) U                                    capital called
    D = d(a) N                                    distributions
    N' = N + C - D + g(a) (N + (C - D) / 2)       NAV at the end of the quarter
    U' = U - C

The growth term applies g to the same Modified Dietz base it was estimated on
(profiles.py), so a projection run on the panel's own funds reproduces the
pooled rates. Calls and distributions fall at quarter ends. Whatever NAV is
left at the end of the horizon is paid out in the last quarter at NAV, which
assumes the residual can be realized at its carrying value.

Source: Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset
Fund Modeling", Journal of Portfolio Management 28(2).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .profiles import Profile

HORIZON_QUARTERS = 60


@dataclasses.dataclass(frozen=True)
class Projection:
    """Projected quarterly flows, one row per fund and one column per quarter.

    calls and dists are dollars at the end of quarters 1..Q. nav has Q + 1
    columns: the starting NAV, then the NAV after each quarter (before the
    residual payout, which is in the last column of dists)."""

    calls: np.ndarray
    dists: np.ndarray
    nav: np.ndarray
    unfunded: np.ndarray

    @property
    def net(self) -> np.ndarray:
        """Distributions less calls, the buyer's cash flow from the fund."""
        return self.dists - self.calls

    @property
    def quarters(self) -> int:
        return self.calls.shape[1]

    def total(self) -> "Projection":
        """The portfolio as one row: every fund's flows added up."""
        return Projection(self.calls.sum(axis=0, keepdims=True), self.dists.sum(axis=0, keepdims=True),
                          self.nav.sum(axis=0, keepdims=True), self.unfunded.sum(axis=0, keepdims=True))

    def subset(self, mask) -> "Projection":
        mask = np.asarray(mask, dtype=bool)
        return Projection(self.calls[mask], self.dists[mask], self.nav[mask], self.unfunded[mask])


def project(nav, unfunded, age, profile: Profile, quarters: int = HORIZON_QUARTERS,
            dist_scale: float = 1.0, liquidate: bool = True) -> Projection:
    """Projects every fund `quarters` quarters ahead (see the module docstring).

    nav, unfunded and age are arrays with one value per fund (dollars, dollars,
    years). Negative NAV or unfunded is treated as zero. `dist_scale`
    multiplies every distribution rate, for a slower or faster exit market
    (capped so no quarter pays out more than the NAV)."""
    n = np.maximum(np.atleast_1d(np.asarray(nav, dtype=float)), 0.0)
    u = np.maximum(np.atleast_1d(np.asarray(unfunded, dtype=float)), 0.0)
    a0 = np.atleast_1d(np.asarray(age, dtype=float))
    if not (len(n) == len(u) == len(a0)):
        raise ValueError("nav, unfunded and age need one value per fund")
    if quarters < 1:
        raise ValueError("quarters must be at least 1")
    funds = len(n)
    calls = np.zeros((funds, quarters))
    dists = np.zeros((funds, quarters))
    navs = np.zeros((funds, quarters + 1))
    unf = np.zeros((funds, quarters + 1))
    navs[:, 0], unf[:, 0] = n, u
    for q in range(quarters):
        a = a0 + q / 4
        c = profile.call_rate(a) * u
        d = np.minimum(dist_scale * profile.dist_rate(a), 1.0) * n
        n = np.maximum(n + c - d + profile.growth(a) * (n + 0.5 * (c - d)), 0.0)
        u = u - c
        calls[:, q], dists[:, q] = c, d
        navs[:, q + 1], unf[:, q + 1] = n, u
    if liquidate:
        dists[:, -1] += n
    return Projection(calls, dists, navs, unf)
