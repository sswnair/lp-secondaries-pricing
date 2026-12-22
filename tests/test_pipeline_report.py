import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from secondaries import charts, cli, data, pipeline, report
from secondaries.market import CAP
from secondaries.pricing import deferred_headline, fund_values, price

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(scope="module")
def results():
    ds = data.load_dataset(sample=True, data=ROOT / "data")
    return pipeline.run(ds)


def test_market_calibration_reprices_the_book(results):
    # At the buyer's IRR the whole buyout book is worth the Jefferies price, in every scenario;
    # so it is at the valuation rate with no fund above its NAV.
    for k in pipeline.SCENARIOS:
        book = results.projections["book"][k]
        assert price(book, results.market_rates[k]) == pytest.approx(results.market_rates["price"], abs=1e-8)
        assert price(book, results.market_rates["value_rate"][k], CAP) == pytest.approx(results.market_rates["price"], abs=1e-8)
        # Capping young funds at NAV takes value away, so the rest is valued at a lower rate.
        assert results.market_rates["value_rate"][k] <= results.market_rates[k]
    # Faster growth needs a higher rate to give the same price.
    assert results.market_rates["recent"] < results.market_rates["base"] < results.market_rates["upside"]


def test_scenario_levels_hold_on_the_book(results):
    book = results.book
    for k, level in results.levels.items():
        g = np.sum(book["nav"] * results.scenario_profiles[k].growth(book["age"])) / book["nav"].sum()
        assert (1 + g) ** 4 - 1 == pytest.approx(level)


def test_value_adds_up_and_respects_the_cap(results):
    v = results.valuation
    funds = v["funds"]
    assert 0.5 < v["value"] < 1.0
    assert funds["value"].sum() / v["nav_ref"] == pytest.approx(v["value"])
    assert (funds["value"] <= funds["nav_pricing"] * CAP + 1e-6).all()
    # The tables by age and by vintage split the same value.
    assert results.by_age["value"].sum() == pytest.approx(funds["value"].sum())
    assert results.by_vintage["value"].sum() == pytest.approx(funds["value"].sum())
    assert v["irr_by_scenario"]["recent"] < v["irr_by_scenario"]["base"] < v["irr_by_scenario"]["upside"]
    # Older funds are worth less of their NAV, as in the market.
    by_age = results.by_age["price"].dropna()
    assert by_age.iloc[0] > by_age.iloc[-1]


def test_returns_fall_as_the_price_rises(results):
    for _, part in results.grid.groupby("scenario"):
        irr = part.sort_values("price")["irr"].to_numpy()
        assert np.all(np.diff(irr) < 0)


def test_the_age_shape_explains_prices_by_age(results):
    for chk in results.age_checks.values():
        assert chk["shaped"]["rmse"] < chk["constant"]["rmse"]
        assert chk["shaped"]["portfolio_price"] == pytest.approx(chk["average"], abs=1e-8)


def test_deferral_check_and_wsib_value(results):
    d = results.deferral_check
    # The deferred share found reproduces Jefferies' uplift, and two years needs less than one.
    assert deferred_headline(d["price"], d["fraction_1y"], 1.0, d["rate"]) - d["price"] == pytest.approx(d["uplift"])
    assert 0 < d["fraction_2y"] < d["fraction_1y"] < 1
    h = results.holder
    # Discounting the same flows at 7.25% instead of the buyer's rate gives more value at the long-run pace.
    assert h["hold_value"]["base"] > results.valuation["value"]
    assert h["hold_value"]["recent"] < h["hold_value"]["base"] < h["hold_value"]["upside"]


def test_backtest_book_costs_the_market_price(results):
    book = results.backtests
    assert len(book) == 3
    assert np.allclose(book["price_paid"], book["market_price"])
    assert book["irr_at_nav"].notna().all() and book["irr_at_market"].notna().all()


def test_forecast_check_is_out_of_sample(results):
    fc = results.forecast
    assert fc["split"] == pd.Timestamp("2024-09-30")
    assert fc["table"].index.min() > fc["split"]
    for errs in fc["errors"].values():
        assert all(np.isfinite(list(errs.values())))


def test_outputs(results, tmp_path):
    path = report.write_outputs(results, tmp_path)
    html = path.read_text()
    for name in ("funds.csv", "by_age.csv", "by_vintage.csv", "profile.csv", "returns_grid.csv", "sensitivities.csv",
                 "implied_history.csv", "age_check.csv", "backtest.csv", "forecast_check.csv", "summary.json"):
        assert (tmp_path / name).exists(), name
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["market_source"] == "sample" and 0 < summary["value"] < 1
    assert summary["data_as_of"]["wsib_report"] == "2026-06-30" and summary["data_as_of"]["jefferies"] == "H1 2026"
    assert "hypothetical" not in html.lower()
    # Self-contained: no external scripts, styles or fonts.
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=|@import|url\(", html)
    # Plain punctuation: no em or en dashes.
    assert "\u2014" not in html and "\u2013" not in html
    assert html.count("<figure") >= 9


def test_no_index_levels_reach_the_outputs(tmp_path):
    """A run on S&P 500 levels set for this test: none of them appear in any output."""
    cache = tmp_path / "cache"
    (cache / "fred").mkdir(parents=True)
    days = pd.bdate_range("2021-12-31", "2026-12-17")
    rng = np.random.default_rng(7)
    levels = 4321.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(days))))
    (cache / "fred" / "SP500.csv").write_text("observation_date,SP500\n" + "".join(f"{d:%Y-%m-%d},{v:.2f}\n" for d, v in zip(days, levels)))
    (cache / "fred" / "DGS10.csv").write_text("observation_date,DGS10\n" + "".join(f"{d:%Y-%m-%d},4.25\n" for d in days))
    ds = data.load_dataset(sample=False, cache=cache, data=ROOT / "data")
    out = tmp_path / "out"
    report.write_outputs(pipeline.run(ds), out)
    text = "".join(p.read_text() for p in out.iterdir())
    for v in levels[-300:]:
        assert f"{v:.2f}" not in text


def test_cli_run_and_arguments(tmp_path, capsys):
    assert cli.main(["run", "--sample", "--data", str(ROOT / "data"), "--out", str(tmp_path), "--rate", "0.15"]) == 0
    out = capsys.readouterr().out
    assert "at 15.00% (given rate)" in out and (tmp_path / "report.html").exists()
    assert cli.main(["run", "--sample", "--data", str(ROOT / "data"), "--out", str(tmp_path), "--vintages", "2012-2017"]) == 0
    assert "vintages 2012 to 2017" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["run", "--vintages", "2017-2012"])
    with pytest.raises(SystemExit):
        cli.main(["run", "--rate", "15"])
    assert cli.vintage_range("2014-2019") == (2014, 2019)


def test_cli_reports_vintages_with_no_funds(tmp_path, capsys):
    assert cli.main(["run", "--sample", "--data", str(ROOT / "data"), "--out", str(tmp_path), "--vintages", "1900-1901"]) == 1
    assert "no interests match" in capsys.readouterr().err


def test_charts_escape_labels_and_carry_tables():
    html = charts.line_chart("t", "Title <b>", "Sub", [0, 1], ["a", "b"],
                             [{"name": "<script>alert(1)</script>", "y": [0.1, 0.2], "slot": 1}], lambda x: f"{x:.0%}", "X")
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "<table>" in html and "Show the numbers" in html
    assert charts.nice_ticks(0.0, 0.93) == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert charts.nice_ticks(-4.3, 1.8)[0] <= -4.3 and charts.nice_ticks(-4.3, 1.8)[-1] >= 1.8


def test_report_wording_helpers():
    assert report.period_words("H1 2026") == "the first half of 2026"
    assert report.period_words("H2 2022") == "the second half of 2022"
    assert report.period_words("FY 2024") == "2024"
    assert report.years_text(6.0) == "6" and report.years_text(7.25) == "7.25"
    assert report.count_words(3.0) == "three" and report.count_words(2.5) == "2.5"
