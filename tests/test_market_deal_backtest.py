import math

import numpy as np
import pandas as pd
import pytest

from secondaries import backtest, deal, market, wsib
from secondaries.cashflows import project
from secondaries.profiles import Profile

FLAT = Profile(edges=(0, np.inf), contribution=(0.1,), distribution=(0.05,), growth_intercept=0.02, growth_slope=0.0)


def _jefferies():
    rows = [
        ("price", "H1 2024", "2024-06-30", "buyout", "all", 0.94),
        ("price", "FY 2024", "2024-12-31", "buyout", "all", 0.94),
        ("price", "H2 2023", "2023-12-31", "buyout", "all", 0.92),
        ("price", "FY 2023", "2023-12-31", "buyout", "all", 0.91),
        ("price", "FY 2023", "2023-12-31", "buyout", "0-3", 0.99),
        ("price", "FY 2023", "2023-12-31", "buyout", "13+", 0.68),
        ("price", "FY 2023", "2023-12-31", "all", "all", 0.85),
    ]
    f = pd.DataFrame(rows, columns=["measure", "period", "as_of", "strategy", "age_bucket", "value"])
    f["as_of"] = pd.to_datetime(f["as_of"])
    return f


def test_vintage_age_and_buckets():
    ages = market.vintage_age("2024-12-31", ["2021-02-01", "2018-12-31", "2015-06-30", "2012-01-01", "2005-01-01"])
    assert ages.tolist() == [3, 6, 9, 12, 19]
    assert market.age_label(ages).tolist() == ["0-3", "4-6", "7-9", "10-12", "13+"]
    assert market.age_label([-1]).tolist() == ["0-3"]


def test_half_year_points_prefer_half_year_figures():
    pts = market.half_year_points(_jefferies())
    # December 2023 has both H2 2023 (0.92) and FY 2023 (0.91): the half-year figure is used.
    # December 2024 has only FY 2024, which stands in.
    assert pts["period"].tolist() == ["H2 2023", "H1 2024", "FY 2024"]
    assert pts["value"].tolist() == [0.92, 0.94, 0.94]


def test_age_curve_in_bucket_order():
    curve = market.age_curve(_jefferies(), "FY 2023")
    assert list(curve.index) == list(market.BUCKET_LABELS)
    assert curve["0-3"] == 0.99 and math.isnan(curve["7-9"])
    with pytest.raises(KeyError):
        market.age_curve(_jefferies(), "FY 2030")


def test_calibration_recovers_the_rate_and_buckets_add_up():
    p = project([100.0, 300.0], [20.0, 5.0], [2.0, 11.0], FLAT)
    labels = ["0-3", "10-12"]
    true_rate = 0.12
    from secondaries.pricing import price
    target = price(p, true_rate)
    assert market.calibrate(p, target) == pytest.approx(true_rate, abs=1e-8)
    table = market.bucket_prices(p, labels, true_rate, cap=None)
    # NAV-weighted bucket prices average back to the portfolio price.
    total = (table["model"] * table["nav"]).sum() / table["nav"].sum()
    assert total == pytest.approx(target)
    assert table.loc["4-6", "funds"] == 0 and math.isnan(table.loc["4-6", "model"])


def test_age_check_scores_the_gaps():
    p = project([100.0, 100.0], [0.0, 0.0], [1.0, 20.0], FLAT)
    curve = pd.Series({"0-3": 0.99, "13+": 0.68}).reindex(market.BUCKET_LABELS)
    out = market.age_check(p, ["0-3", "13+"], 0.90, curve)
    assert out["portfolio_price"] == pytest.approx(0.90)
    gaps = out["table"]["gap"].dropna()
    assert out["rmse"] == pytest.approx(float(np.sqrt((gaps ** 2).mean())))


def _panel():
    rows = []
    # Fund A: NAV 100 at the purchase, distributes 10 in each of two quarters, ends at 90.
    for q, paid, dist, nav in (("2025-03-31", 50, 0, 100), ("2025-06-30", 50, 10, 95), ("2025-09-30", 50, 20, 90)):
        rows.append((q, "Fund A, L.P.", "Corporate Finance/Buyout - Mid", "2015-01-01", 60, paid, 10, nav, dist))
    f = pd.DataFrame(rows, columns=["quarter", "fund", "strategy", "initial_date", "committed", "paid_in", "unfunded", "nav",
                                    "distributed"])
    f["quarter"] = pd.to_datetime(f["quarter"])
    f["initial_date"] = pd.to_datetime(f["initial_date"])
    f["tvpi"] = np.nan
    f["irr"] = np.nan
    panel, _ = wsib.link_funds(f)
    return panel, wsib.quarterly_flows(panel)


def test_replay_purchase_by_hand():
    panel, flows = _panel()
    fid = panel["fund_id"].iloc[0]
    out = backtest.replay_purchase(panel, flows, [fid], "2025-03-31", "2025-09-30", pd.Series({fid: 0.9}))
    # Pay 0.9 x 100 = 90; receive 10 after a quarter and 10 + 90 (NAV at the end) after two.
    # -90 + 10 x + 100 x^2 = 0 with x = (1 + r)^-0.25 gives x = 0.9, so r = 0.9^-4 - 1 = 52.4157%.
    assert out["paid"] == pytest.approx(90.0)
    assert out["irr"] == pytest.approx(0.9 ** -4 - 1)
    assert out["moic"] == pytest.approx(110 / 90)
    # Sold at 80% of NAV at the end instead: -90 + 10 x + (10 + 72) x^2 = 0.
    sold = backtest.replay_purchase(panel, flows, [fid], "2025-03-31", "2025-09-30", pd.Series({fid: 0.9}),
                                    pd.Series({fid: 0.8}))
    x = (-10 + math.sqrt(100 + 4 * 82 * 90)) / (2 * 82)
    assert sold["irr"] == pytest.approx(x ** -4 - 1)
    with pytest.raises(ValueError):
        backtest.replay_purchase(panel, flows, [fid, "missing"], "2025-03-31", "2025-09-30", pd.Series({fid: 0.9}))


def test_holdings_and_summary():
    panel, _ = _panel()
    h = deal.holdings_at(panel, "2025-09-30", min_nav=1)
    assert len(h) == 1 and h["vintage"].iloc[0] == 2015 and h["vintage_age"].iloc[0] == 10
    assert h["age_bucket"].iloc[0] == "10-12"
    assert h["age"].iloc[0] == pytest.approx((pd.Timestamp("2025-09-30") - pd.Timestamp("2015-01-01")).days / 365.25)
    assert len(deal.select(h, (2014, 2016))) == 1
    with pytest.raises(ValueError):
        deal.select(h, (2018, 2019))


def test_summary_and_cash_tables():
    funds = pd.DataFrame({"fund": ["A", "B", "C"], "nav": [50.0, 30.0, 20.0], "unfunded": [1.0, 2.0, 3.0],
                          "committed": [60.0, 40.0, 30.0], "age": [10.0, 8.0, 12.0], "vintage": [2015, 2017, 2013]})
    s = deal.summary(funds)
    # Weighted age (500 + 240 + 240) / 100 = 9.8; the largest is A at 50%.
    assert s["weighted_age"] == pytest.approx(9.8) and s["largest_share"] == 0.5 and s["largest_fund"] == "A"
    assert s["top10_share"] == 1.0 and s["vintage_from"] == 2013
    p = project([100.0], [0.0], [10.0], FLAT, quarters=8).total()
    table = deal.yearly_flows(p, price_paid=90.0)
    assert list(table.index) == [1, 2]
    assert table["cumulative"].iloc[-1] == pytest.approx(p.net.sum() - 90.0)
    assert deal.payback_years(p, 90.0) == 2.0  # the residual paid in the last quarter repays the price
    assert math.isnan(deal.payback_years(p, 1e6))


def test_returns_at_price():
    # Pay 100% of a NAV of 100, get 110 at the fourth quarter end: 10% a year, 1.1x.
    r = deal.returns_at_price(1.0, 100.0, [0, 0, 0, 110.0])
    assert r["irr"] == pytest.approx(0.10) and r["moic"] == pytest.approx(1.1)


def test_age_check_caps_young_funds_at_nav():
    # A young fund growing 6% a quarter is worth more than its NAV at 10%; capped, it counts at NAV.
    fast = Profile(edges=(0, np.inf), contribution=(0.0,), distribution=(0.05,), growth_intercept=0.06, growth_slope=0.0)
    p = project([100.0, 100.0], [0.0, 0.0], [1.0, 12.0], fast)
    from secondaries.pricing import fund_values
    assert fund_values(p, 0.10)[0] > 100.0
    capped = market.bucket_prices(p, ["0-3", "10-12"], 0.10)
    assert capped.loc["0-3", "model"] == pytest.approx(1.0)


def test_flat_profile_is_pooled():
    flows = pd.DataFrame({"prev_unfunded": [100.0, 0.0], "contribution": [10.0, 0.0], "prev_nav": [50.0, 150.0],
                          "distribution": [5.0, 15.0], "base": [52.5, 142.5], "gain": [1.0, 3.0]})
    p = backtest.flat_profile(FLAT, flows)
    # c = 10 / 100, d = 20 / 200, g = 4 / 195
    assert p.call_rate([7])[0] == pytest.approx(0.1)
    assert p.dist_rate([7])[0] == pytest.approx(0.1)
    assert p.growth([0, 30]).tolist() == pytest.approx([4 / 195] * 2)
