import math

import numpy as np
import pandas as pd
import pytest

from secondaries import profiles
from secondaries.profiles import Profile


def _flows(rows):
    cols = ["age", "prev_unfunded", "contribution", "prev_nav", "distribution", "gain", "base"]
    f = pd.DataFrame(rows, columns=cols)
    f["group"] = "buyout"
    f["secondary_purchase"] = False
    f["quarter"] = pd.Timestamp("2025-06-30")
    f["growth"] = f["gain"] / f["base"]
    return f


def test_age_bucket():
    # Edges 0, 1, ..., 10, 12, 15: age 0.5 -> bucket 0, 10.0 -> 10 ([10, 12)), 14.9 -> 11, 40 -> 12; negative -> 0.
    assert profiles.age_bucket([0.5, 10.0, 14.9, 40, -1]).tolist() == [0, 10, 11, 12, 0]


def test_pooled_rates_by_hand():
    f = _flows([
        # age, U(t-1), C, NAV(t-1), D, G, B
        (0.5, 100.0, 10.0, 50.0, 1.0, 2.0, 54.5),
        (0.7, 100.0, 30.0, 150.0, 3.0, 4.0, 163.5),
        (5.5, 0.0, 0.0, 200.0, 20.0, -4.0, 190.0),
    ])
    t = profiles.pooled_rates(f).set_index("bucket")
    # Bucket 0: contribution (10 + 30) / (100 + 100) = 0.2; distribution (1 + 3) / (50 + 150) = 0.02;
    # growth (2 + 4) / (54.5 + 163.5) = 6 / 218.
    assert t.loc[0, "contribution_rate"] == pytest.approx(0.2)
    assert t.loc[0, "distribution_rate"] == pytest.approx(0.02)
    assert t.loc[0, "growth"] == pytest.approx(6 / 218)
    assert t.loc[0, "observations"] == 2
    # Bucket 5: no unfunded, so no contribution rate; distribution 20 / 200 = 0.1; growth -4 / 190.
    assert math.isnan(t.loc[5, "contribution_rate"])
    assert t.loc[5, "distribution_rate"] == pytest.approx(0.1)
    assert t.loc[5, "growth"] == pytest.approx(-4 / 190)
    # Empty buckets give NaN, not an error.
    assert math.isnan(t.loc[9, "distribution_rate"]) and t.loc[9, "observations"] == 0


def test_weighted_line_exact_fit():
    # y = 1 + 2x through (0, 1), (1, 3), (2, 5): slope 2, intercept 1, R^2 = 1.
    fit = profiles.weighted_line([0, 1, 2], [1, 3, 5], [1, 1, 1])
    assert fit["slope"] == pytest.approx(2) and fit["intercept"] == pytest.approx(1)
    assert fit["r2"] == pytest.approx(1) and fit["se_slope"] == pytest.approx(0, abs=1e-12)


def test_weighted_line_weights_by_hand():
    # Points (0, 0), (1, 1), (2, 0) with weights 1, 1, 2:
    # xm = (0 + 1 + 4) / 4 = 1.25, ym = (0 + 1 + 0) / 4 = 0.25
    # Sxy = 1(-1.25)(-0.25) + 1(-0.25)(0.75) + 2(0.75)(-0.25) = 0.3125 - 0.1875 - 0.375 = -0.25
    # Sxx = 1(1.5625) + 1(0.0625) + 2(0.5625) = 2.75; slope = -0.25 / 2.75 = -1/11
    fit = profiles.weighted_line([0, 1, 2], [0, 1, 0], [1, 1, 2])
    assert fit["slope"] == pytest.approx(-1 / 11)
    assert fit["intercept"] == pytest.approx(0.25 + 1.25 / 11)
    # Doubling every weight changes nothing, standard errors included.
    fit2 = profiles.weighted_line([0, 1, 2], [0, 1, 0], [2, 2, 4])
    assert fit2["se_slope"] == pytest.approx(fit["se_slope"])


def test_weighted_line_needs_spread():
    with pytest.raises(ValueError):
        profiles.weighted_line([1, 1, 1], [1, 2, 3], [1, 1, 1])
    with pytest.raises(ValueError):
        profiles.weighted_line([1, 2], [1, 2], [1, 1])


def test_growth_line_caps_age_and_drops_small_funds():
    f = _flows([
        (0.0, 0, 0, 100e6, 0, 4e6, 100e6),     # growth 0.04 at age 0
        (10.0, 0, 0, 100e6, 0, 0.0, 100e6),    # growth 0.00 at age 10
        (20.0, 0, 0, 100e6, 0, -2e6, 100e6),   # growth -0.02 at age 20, capped to 15
        (5.0, 0, 0, 1e5, 0, 9e5, 1e5),         # growth 9.0 on a $100,000 base: left out
    ])
    fit = profiles.growth_line(f, cap=15)
    # Through (0, 0.04), (10, 0), (15, -0.02): exactly y = 0.04 - 0.004 x.
    assert fit["slope"] == pytest.approx(-0.004) and fit["intercept"] == pytest.approx(0.04)
    assert fit["n"] == 3


def test_market_regression_recovers_known_line():
    idx = pd.date_range("2023-03-31", periods=8, freq="QE")
    x = pd.Series([0.05, -0.02, 0.08, 0.01, -0.04, 0.10, 0.03, -0.01], index=idx)
    y = 0.01 + 0.5 * x
    reg = profiles.market_regression(y, x)
    assert reg["alpha"] == pytest.approx(0.01) and reg["beta"] == pytest.approx(0.5) and reg["r2"] == pytest.approx(1)
    # With a lag, a response that comes a quarter late is found in the second beta.
    y_late = 0.01 + 0.3 * x.shift(1)
    reg1 = profiles.market_regression(y_late, x, lags=1)
    assert reg1["betas"] == pytest.approx([0.0, 0.3], abs=1e-10)
    assert reg1["quarters"] == 7


def test_market_regression_needs_enough_quarters():
    idx = pd.date_range("2023-03-31", periods=2, freq="QE")
    with pytest.raises(ValueError):
        profiles.market_regression(pd.Series([0.01, 0.02], index=idx), pd.Series([0.1, 0.2], index=idx))


def test_profile_rates_and_shift():
    p = Profile(edges=(0, 5, np.inf), contribution=(0.1, 0.02), distribution=(0.01, 0.08),
                growth_intercept=0.04, growth_slope=-0.004, growth_cap=15)
    assert p.call_rate([1, 6]).tolist() == [0.1, 0.02]
    assert p.dist_rate([4.99, 5.0]).tolist() == [0.01, 0.08]
    # g(20) uses the capped age: 0.04 - 0.004 * 15 = -0.02.
    assert p.growth([0, 10, 20]).tolist() == pytest.approx([0.04, 0.0, -0.02])
    assert p.shifted(0.01).growth([0])[0] == pytest.approx(0.05)


def test_level_shift_by_hand():
    p = Profile(edges=(0, np.inf), contribution=(0.1,), distribution=(0.05,), growth_intercept=0.04,
                growth_slope=-0.004, growth_cap=15)
    # g(5) = 0.02 and g(10) = 0.0; NAV-weighted (100, 300): (2 + 0) / 400 = 0.005 a quarter.
    # Target 10% a year = 1.1^(1/4) - 1 = 0.0241137 a quarter, so the shift is 0.0191137.
    shift = profiles.level_shift(p, 0.10, [100, 300], [5, 10])
    assert shift == pytest.approx(1.1 ** 0.25 - 1 - 0.005)
    shifted = p.shifted(shift)
    weighted = np.sum(np.array([100, 300]) * shifted.growth([5, 10])) / 400
    assert profiles.annual(weighted) == pytest.approx(0.10)


def test_annual_and_quarterly_are_inverse():
    assert profiles.annual(0.02) == pytest.approx(1.02 ** 4 - 1)
    assert profiles.quarterly(profiles.annual(0.0175)) == pytest.approx(0.0175)


def test_fill_gaps():
    assert profiles.fill_gaps([np.nan, 0.1, np.nan, 0.3, np.nan]).tolist() == [0.1, 0.1, 0.3, 0.3, 0.3]


def test_estimate_profile_skips_secondary_purchases():
    f = _flows([(1.0, 100.0, 10.0, 100.0, 5.0, 2.0, 102.5), (6.0, 50.0, 5.0, 100.0, 10.0, 1.0, 97.5),
                (12.0, 10.0, 0.0, 100.0, 10.0, -1.0, 95.0)])
    f = pd.concat([f, f.assign(secondary_purchase=True, contribution=999.0)], ignore_index=True)
    f["base"] = f["base"] * 1e6
    f["gain"] = f["gain"] * 1e6
    profile, table, line = profiles.estimate_profile(f)
    assert table["observations"].sum() == 3
    assert profile.call_rate([1.0])[0] == pytest.approx(0.1)
