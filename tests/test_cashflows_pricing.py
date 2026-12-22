import math

import numpy as np
import pytest

from secondaries import pricing
from secondaries.cashflows import Projection, project
from secondaries.profiles import Profile

FLAT = Profile(edges=(0, np.inf), contribution=(0.1,), distribution=(0.05,), growth_intercept=0.02, growth_slope=0.0)


def test_projection_two_quarters_by_hand():
    p = project([100.0], [50.0], [4.0], FLAT, quarters=2, liquidate=False)
    # Quarter 1: C = 0.1 x 50 = 5, D = 0.05 x 100 = 5,
    #            NAV = 100 + 5 - 5 + 0.02 (100 + 0) = 102, unfunded 45.
    # Quarter 2: C = 4.5, D = 5.1, NAV = 102 + 4.5 - 5.1 + 0.02 (102 + (4.5 - 5.1) / 2) = 101.4 + 2.034 = 103.434.
    assert p.calls[0].tolist() == pytest.approx([5.0, 4.5])
    assert p.dists[0].tolist() == pytest.approx([5.0, 5.1])
    assert p.nav[0].tolist() == pytest.approx([100.0, 102.0, 103.434])
    assert p.unfunded[0].tolist() == pytest.approx([50.0, 45.0, 40.5])


def test_projection_pays_out_the_residual():
    p = project([100.0], [0.0], [4.0], FLAT, quarters=2, liquidate=True)
    # Quarter 1: NAV 100 - 5 + 0.02 (100 - 2.5) = 96.95.
    # Quarter 2: D = 4.8475, NAV 96.95 - 4.8475 + 0.02 (96.95 - 2.42375) = 92.1025 + 1.890525 = 93.993025,
    # all of it paid out with the quarter's distribution.
    assert p.dists[0, 1] == pytest.approx(4.8475 + 93.993025)
    assert p.nav[0, -1] == pytest.approx(93.993025)


def test_projection_edge_cases():
    # A fund with nothing left projects to nothing.
    p = project([0.0], [0.0], [10.0], FLAT, quarters=4)
    assert p.calls.sum() == 0 and p.dists.sum() == 0
    # Negative inputs are read as zero.
    p = project([-5.0], [-1.0], [3.0], FLAT, quarters=1)
    assert p.nav[0, 0] == 0 and p.unfunded[0, 0] == 0
    # A fund with only unfunded capital builds NAV from its calls.
    p = project([0.0], [100.0], [0.0], FLAT, quarters=1, liquidate=False)
    # C = 10, D = 0, NAV = 0 + 10 + 0.02 (0 + 5) = 10.1
    assert p.nav[0, 1] == pytest.approx(10.1)
    with pytest.raises(ValueError):
        project([1.0, 2.0], [1.0], [1.0], FLAT)
    with pytest.raises(ValueError):
        project([1.0], [1.0], [1.0], FLAT, quarters=0)


def test_distribution_scale_is_capped_at_the_whole_nav():
    p = project([100.0], [0.0], [1.0], FLAT, quarters=1, dist_scale=50.0, liquidate=False)
    # 50 x 5% = 250% of NAV is capped at 100%: the whole starting NAV is paid out.
    # Paid at mid-quarter, it still earned growth for half the quarter:
    # NAV = 100 - 100 + 0.02 (100 + (0 - 100) / 2) = 1.0.
    assert p.dists[0, 0] == pytest.approx(100.0) and p.nav[0, 1] == pytest.approx(1.0)


def test_projection_total_and_subset():
    p = project([100.0, 50.0], [10.0, 0.0], [2.0, 8.0], FLAT, quarters=3)
    t = p.total()
    assert t.calls.shape == (1, 3) and t.dists.sum() == pytest.approx(p.dists.sum())
    assert p.subset([False, True]).nav[0, 0] == 50.0


def test_present_value_by_hand():
    # 0.6 received after two quarters (t = 0.5) at 10%: 0.6 / 1.1^0.5 = 0.572078.
    assert pricing.present_value([0.0, 0.6], 0.10) == pytest.approx(0.6 / 1.1 ** 0.5)
    assert pricing.years(3).tolist() == [0.25, 0.5, 0.75]


def _one_flow(amount, nav0=100.0):
    return Projection(calls=np.array([[0.0]]), dists=np.array([[amount]]), nav=np.array([[nav0, 0.0]]),
                      unfunded=np.array([[0.0, 0.0]]))


def test_price_and_implied_rate_by_hand():
    proj = _one_flow(110.0)
    # 110 in a quarter is worth 100 today at r = 1.1^4 - 1 = 46.41%.
    assert pricing.price(proj, 1.1 ** 4 - 1) == pytest.approx(1.0)
    assert pricing.implied_rate(proj, 1.0) == pytest.approx(1.1 ** 4 - 1)
    # Paying 110 / 1.05 for it earns 1.05^4 - 1.
    assert pricing.implied_rate(proj, 1.1 / 1.05) == pytest.approx(1.05 ** 4 - 1)
    assert math.isnan(pricing.price(_one_flow(10.0, nav0=0.0), 0.1))


def test_implied_rate_inverts_price_on_a_real_projection():
    p = project([100.0, 40.0], [30.0, 5.0], [3.0, 9.0], FLAT)
    r = pricing.implied_rate(p, 0.85)
    assert pricing.price(p, r) == pytest.approx(0.85)
    # A price no rate can reach gives NaN.
    assert math.isnan(pricing.implied_rate(_one_flow(110.0), 50.0))


def test_fund_prices():
    p = project([100.0, 0.0], [0.0, 10.0], [5.0, 1.0], FLAT, quarters=4)
    prices = pricing.fund_prices(p, 0.10)
    assert prices[0] == pytest.approx(pricing.present_value(p.net[0], 0.10) / 100.0)
    assert math.isnan(prices[1])


def test_irr_by_hand():
    # Pay 100, get 105 in half a year: (1 + r)^0.5 = 1.05, r = 10.25%.
    assert pricing.irr([-100, 105], [0, 0.5]) == pytest.approx(0.1025)
    # Pay 100, get 110 in a year.
    assert pricing.irr([-100, 110], [0, 1]) == pytest.approx(0.10)
    # A loss: pay 100, get 80 in a year.
    assert pricing.irr([-100, 80], [0, 1]) == pytest.approx(-0.20)
    # No sign change, or mismatched inputs: no IRR.
    assert math.isnan(pricing.irr([100, 10], [0, 1]))
    assert math.isnan(pricing.irr([-100, 10], [0]))
    assert math.isnan(pricing.irr([], []))


def test_moic_and_buyer_flows():
    amounts, t = pricing.buyer_flows(90.0, [10.0, -5.0, 100.0])
    assert amounts.tolist() == [-90.0, 10.0, -5.0, 100.0]
    assert t.tolist() == [0.0, 0.25, 0.5, 0.75]
    # (10 + 100) / (90 + 5) = 110 / 95
    assert pricing.moic(amounts) == pytest.approx(110 / 95)
    assert math.isnan(pricing.moic([5.0, 3.0]))


def test_deferred_price_by_hand():
    # Cash price 90%, 30% deferred a year, buyer at 15%:
    # 0.9 / (0.7 + 0.3 / 1.15) = 0.9 / 0.9608696 = 0.9366516.
    head = pricing.deferred_headline(0.9, 0.3, 1.0, 0.15)
    assert head == pytest.approx(0.9 / (0.7 + 0.3 / 1.15))
    assert pricing.deferred_headline(0.9, 0.0, 1.0, 0.15) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        pricing.deferred_headline(0.9, 1.5, 1.0, 0.15)


def test_deferred_fraction_inverts_the_headline():
    # A 4-point uplift on 94% at 12%: f = (1 - 0.94 / 0.98) / (1 - 1 / 1.12) = 0.0408163 / 0.1071429 = 0.380952.
    f = pricing.deferred_fraction_for_uplift(0.94, 0.04, 1.0, 0.12)
    assert f == pytest.approx((1 - 0.94 / 0.98) / (1 - 1 / 1.12))
    assert pricing.deferred_headline(0.94, f, 1.0, 0.12) == pytest.approx(0.98)
    # An uplift no deferral can give, or a rate of zero, gives NaN.
    assert math.isnan(pricing.deferred_fraction_for_uplift(0.94, 0.5, 1.0, 0.12))
    assert math.isnan(pricing.deferred_fraction_for_uplift(0.94, 0.04, 1.0, 0.0))


def test_fund_values_with_a_cap():
    p = project([100.0, 50.0], [0.0, 0.0], [1.0, 1.0], FLAT, quarters=4)
    pv = pricing.present_value(p.net, 0.0)
    # At a zero rate each fund is worth all its future flows, more than its NAV here; capped at NAV it is worth NAV.
    assert (pv > np.array([100.0, 50.0])).all()
    assert pricing.fund_values(p, 0.0, cap=1.0).tolist() == pytest.approx([100.0, 50.0])
    assert pricing.price(p, 0.0, cap=1.0) == pytest.approx(1.0)
    assert pricing.fund_prices(p, 0.0, cap=0.9).tolist() == pytest.approx([0.9, 0.9])
    # With a cap the implied rate still reprices the portfolio.
    r = pricing.implied_rate(p, 0.95, cap=1.0)
    assert pricing.price(p, r, cap=1.0) == pytest.approx(0.95)


def test_market_adjustment_by_hand():
    # Beta 0.2 and the index down 5% since the reference date: 1 + 0.2 x -0.05 = 0.99.
    assert pricing.market_adjustment(0.2, -0.05) == pytest.approx(0.99)
    assert pricing.market_adjustment(0.0, 0.3) == 1.0
