import math

import numpy as np
import pandas as pd
import pytest

from secondaries import wsib

# Real rows from WSIB's reports (June 30, 2026 unless noted).
ADVENT = ("Advent International GPE VII-B, L.P. 8/27/2012 400,000,000 384,020,122 16,000,020 21,756,027 "
          "666,657,495 688,413,522 1.8x 304,393,400 12.98%")
UNCALLED = "Bridgepoint Europe VIII, L.P. N/A 199,642,545 - 199,642,545 - - - N/A - N/A"
NEGATIVE = ("Francisco Partners VII, L.P. 11/8/2023 300,000,000 2,250,000 297,750,000 (1,022,222) - (1,022,222) "
            "-0.5x (3,272,222) N/A")  # December 2023
ABOVE_100 = ("TPG Partners X, L.P. 10/6/2025 600,000,000 4,989,302 595,010,698 20,170,332 - 20,170,332 4.0x "
             "15,181,030 > 100%")  # December 2025
TYPO = ("KKR Asian Fund, L.P. 7/3/2007 400,000,000 516,069,908 682,717 (2,351,159 873,153,423 870,802,264 1.7x "
        "354,732,356 13.57%")  # December 2023: closing parenthesis missing in the report
NEG_IRR = ("Blackstone Capital Partners Asia II, L.P. 11/21/2022 250,000,000 27,080,094 222,919,906 20,619,496 - "
           "20,619,496 0.8x (6,460,598) (32.52%)")  # March 2023
SUBTOTAL = ("Subtotal Corporate Finance/Buyout - Large 20,876,505,979 20,585,266,851 2,971,746,060 9,905,593,470 "
            "22,281,218,581 32,186,812,050 1.6x 11,601,545,199 11.43%")
TOTAL = ("Total Portfolio $106,132,603,988 $98,425,715,908 $18,478,964,690 $54,951,487,899 $108,213,008,449 "
         "$163,164,496,349 1.7x $64,738,780,441 13.13%")


def test_parse_number():
    assert wsib.parse_number("1,234,567") == 1234567.0
    assert wsib.parse_number("(6,460,598)") == -6460598.0
    assert wsib.parse_number("-") == 0.0
    assert wsib.parse_number("$98,425,715,908") == 98425715908.0
    # The report's typo: an opening parenthesis alone still means negative.
    assert wsib.parse_number("(2,351,159") == -2351159.0


def test_parse_multiple_and_irr():
    assert wsib.parse_multiple("1.8x") == 1.8
    assert wsib.parse_multiple("-0.9x") == -0.9
    assert math.isnan(wsib.parse_multiple("N/A"))
    assert wsib.parse_irr("12.98%") == pytest.approx(0.1298)
    assert wsib.parse_irr("(32.52%)") == pytest.approx(-0.3252)
    assert math.isnan(wsib.parse_irr("> 100%"))
    assert math.isnan(wsib.parse_irr("N/A"))


def test_parse_line_reads_every_column():
    row = wsib.parse_line(ADVENT)
    assert row["fund"] == "Advent International GPE VII-B, L.P."
    assert row["initial_date"] == pd.Timestamp("2012-08-27")
    assert row["committed"] == 400_000_000
    assert row["paid_in"] == 384_020_122
    assert row["unfunded"] == 16_000_020
    assert row["nav"] == 21_756_027
    assert row["distributed"] == 666_657_495
    assert row["tvpi"] == 1.8
    assert row["irr"] == pytest.approx(0.1298)
    # The row's own arithmetic: 21,756,027 + 666,657,495 = 688,413,522 total value,
    # and 688,413,522 - 384,020,122 = 304,393,400 gain.
    assert row["total"] == row["nav"] + row["distributed"]
    assert row["gain"] == row["total"] - row["paid_in"]


def test_parse_line_edge_cases():
    uncalled = wsib.parse_line(UNCALLED)
    assert uncalled["initial_date"] is None and uncalled["paid_in"] == 0 and uncalled["unfunded"] == 199_642_545
    assert math.isnan(uncalled["tvpi"]) and math.isnan(uncalled["irr"])
    negative = wsib.parse_line(NEGATIVE)
    assert negative["nav"] == -1_022_222 and negative["tvpi"] == -0.5
    assert math.isnan(wsib.parse_line(ABOVE_100)["irr"])
    typo = wsib.parse_line(TYPO)
    assert typo["nav"] == -2_351_159 and typo["total"] == typo["nav"] + typo["distributed"]
    assert wsib.parse_line(NEG_IRR)["irr"] == pytest.approx(-0.3252)


def test_lines_that_are_not_rows():
    assert wsib.parse_line(SUBTOTAL) is None
    assert wsib.parse_line(TOTAL) is None
    assert wsib.parse_line("Corporate Finance/Buyout - Large Contributions Unfunded - Local") is None
    assert wsib.parse_line("") is None
    assert wsib.parse_subtotal(SUBTOTAL)["strategy"] == "Corporate Finance/Buyout - Large"


def _mini_report():
    """A cut-down report: two buyout funds and a block whose heading is spelled
    differently from its subtotal, as in WSIB's reports. Subtotals are the sums:
    committed 400,000,000 + 250,000,000 = 650,000,000; NAV 21,756,027 + 20,619,496 = 42,375,523."""
    return [
        "Washington State Investment Board",
        "Performance Summary By Strategy (Base)",
        "As of June 30, 2026",
        "Corporate Finance/Buyout - Large Contributions Unfunded - Local Adjusted Market Value Distributions",
        ADVENT,
        NEG_IRR,
        "Subtotal Corporate Finance/Buyout - Large 650,000,000 411,100,216 238,919,926 42,375,523 666,657,495 "
        "709,033,018 1.7x 297,932,802 10.00%",
        "Special Situation",
        "HarbourVest Partners II, L.P. 11/25/1985 10,000,000 10,000,000 - - 19,369,421 19,369,421 1.9x 9,369,421 8.49%",
        "Subtotal Special Situations 10,000,000 10,000,000 - - 19,369,421 19,369,421 1.9x 9,369,421 8.49%",
        TOTAL,
        "Hamilton Lane | 2-1",
    ]


def test_parse_lines_takes_the_strategy_from_the_next_subtotal():
    rows, subtotals, unread = wsib.parse_lines(_mini_report())
    assert unread == []
    assert list(rows["strategy"]) == ["Corporate Finance/Buyout - Large"] * 2 + ["Special Situations"]
    checks = wsib.reconcile(rows, subtotals)
    assert checks["ok"].all()
    assert wsib.check_rows(rows).empty


def test_parse_report_and_its_checks():
    rows, summary = wsib.parse_report(_mini_report())
    assert summary["quarter"] == pd.Timestamp("2026-06-30")
    assert summary["funds"] == 3
    assert list(rows.columns) == wsib.COLUMNS
    # A subtotal that does not add up stops the build.
    lines = _mini_report()
    lines[6] = lines[6].replace("42,375,523", "42,375,623")
    with pytest.raises(ValueError, match="off by \\$100"):
        wsib.parse_report(lines)
    # So does a line with amounts that cannot be read.
    lines = _mini_report()
    lines.insert(5, "Mystery Fund 1/1/2020 1,000,000 1,000,000 garbled")
    with pytest.raises(ValueError, match="could not be read"):
        wsib.parse_report(lines)


def test_report_quarter_from_file_name():
    import pathlib
    assert wsib.report_quarter("no date here", pathlib.Path("ir093025.pdf")) == pd.Timestamp("2025-09-30")
    with pytest.raises(ValueError):
        wsib.report_quarter("no date here")


def _panel(rows):
    frame = pd.DataFrame(rows, columns=["quarter", "fund", "strategy", "initial_date", "committed", "paid_in", "unfunded",
                                        "nav", "distributed"])
    frame["quarter"] = pd.to_datetime(frame["quarter"])
    frame["initial_date"] = pd.to_datetime(frame["initial_date"])
    frame["tvpi"] = np.nan
    frame["irr"] = np.nan
    return frame


BUYOUT = "Corporate Finance/Buyout - Mid"


def test_link_funds_finds_renames_and_punctuation():
    panel = _panel([
        ("2025-09-30", "Trident IX, L.P.", BUYOUT, "2022-06-24", 300e6, 310e6, 27e6, 360e6, 40e6),
        ("2025-12-31", "Stone Point Fund IX, L.P.", BUYOUT, "2022-06-24", 300e6, 315e6, 27e6, 365e6, 45e6),
        ("2025-09-30", "Alpha Fund V, L.P.", BUYOUT, "2015-01-01", 100e6, 90e6, 10e6, 50e6, 80e6),
        ("2025-12-31", "Alpha Fund V L.P", BUYOUT, "2015-01-01", 100e6, 90e6, 10e6, 48e6, 84e6),
        # Same date and strategy but a different size: not a rename.
        ("2025-09-30", "Gone Fund I, L.P.", BUYOUT, "2010-03-01", 50e6, 50e6, 0, 1e6, 70e6),
        ("2025-12-31", "New Fund I, L.P.", BUYOUT, "2010-03-01", 500e6, 20e6, 480e6, 20e6, 0),
    ])
    linked, links = wsib.link_funds(panel)
    assert list(links["new_name"]) == ["Stone Point Fund IX, L.P."]
    assert linked.loc[linked["quarter"] == "2025-09-30", "fund"].tolist().count("Stone Point Fund IX, L.P.") == 1
    assert linked["fund_id"].nunique() == 4  # Stone Point, Alpha, Gone, New
    assert set(linked.loc[linked["fund"].str.startswith("Alpha"), "fund"]) == {"Alpha Fund V L.P"}
    assert (linked["group"] == "buyout").all()


def test_link_funds_rejects_duplicate_names():
    panel = _panel([
        ("2025-09-30", "Same Fund, L.P.", BUYOUT, "2020-01-01", 1, 1, 0, 1, 0),
        ("2025-09-30", "Same Fund L.P.", BUYOUT, "2020-01-01", 1, 1, 0, 1, 0),
    ])
    with pytest.raises(ValueError, match="share a name"):
        wsib.link_funds(panel)


def test_quarterly_flows_by_hand():
    panel = _panel([
        ("2025-03-31", "Beta Fund, L.P.", BUYOUT, "2020-03-31", 100e6, 60e6, 40e6, 70e6, 10e6),
        ("2025-06-30", "Beta Fund, L.P.", BUYOUT, "2020-03-31", 100e6, 64e6, 36e6, 72e6, 16e6),
        # A gap of two quarters is not one step and gives no flow row.
        ("2025-12-31", "Beta Fund, L.P.", BUYOUT, "2020-03-31", 100e6, 66e6, 34e6, 75e6, 20e6),
    ])
    linked, _ = wsib.link_funds(panel)
    flows = wsib.quarterly_flows(linked)
    assert len(flows) == 1
    row = flows.iloc[0]
    # C = 64 - 60 = 4; D = 16 - 10 = 6; G = 72 - 70 - 4 + 6 = 4; B = 70 + (4 - 6) / 2 = 69.
    assert row["contribution"] == 4e6
    assert row["distribution"] == 6e6
    assert row["gain"] == 4e6
    assert row["base"] == 69e6
    assert row["growth"] == pytest.approx(4 / 69)
    # Age at the start of the quarter: March 31, 2020 to March 31, 2025 = 1,826 days = 4.9993 years.
    assert row["age"] == pytest.approx(1826 / 365.25)


def test_quarterly_flows_with_no_nav_has_no_growth():
    panel = _panel([
        ("2025-03-31", "Gamma Fund, L.P.", BUYOUT, "2025-01-15", 100e6, 0, 100e6, 0, 0),
        ("2025-06-30", "Gamma Fund, L.P.", BUYOUT, "2025-01-15", 100e6, 5e6, 95e6, 4e6, 0),
    ])
    linked, _ = wsib.link_funds(panel)
    row = wsib.quarterly_flows(linked).iloc[0]
    # B = 0 + (5 - 0) / 2 = 2.5 > 0, so growth is defined: G = 4 - 0 - 5 + 0 = -1, g = -1 / 2.5 = -0.4.
    assert row["growth"] == pytest.approx(-0.4)
    flat = _panel([
        ("2025-03-31", "Delta Fund, L.P.", BUYOUT, "2025-01-15", 100e6, 0, 100e6, 0, 0),
        ("2025-06-30", "Delta Fund, L.P.", BUYOUT, "2025-01-15", 100e6, 0, 100e6, 0, 0),
    ])
    linked, _ = wsib.link_funds(flat)
    assert math.isnan(wsib.quarterly_flows(linked).iloc[0]["growth"])


def test_panel_round_trip(tmp_path):
    rows, _ = wsib.parse_report(_mini_report())
    wsib.write_panel(rows, tmp_path / "panel.csv")
    back = wsib.read_panel(tmp_path / "panel.csv")
    assert len(back) == 3
    assert back["quarter"].iloc[0] == pd.Timestamp("2026-06-30")
    assert back["nav"].sum() == rows["nav"].sum()


def test_stored_panel_reconciles_with_itself():
    """The panel in data/ covers 14 quarters and every fund has a known strategy."""
    import pathlib
    panel = wsib.read_panel(pathlib.Path(__file__).parents[1] / "data" / "wsib" / "panel.csv")
    assert panel["quarter"].nunique() == 14
    assert set(panel["strategy"]) <= set(wsib.STRATEGY_GROUPS)
    assert panel.groupby("quarter").size().min() >= 400
    june = panel[panel["quarter"] == "2026-06-30"]
    # The June 30, 2026 report's Total Portfolio line: NAV $54,951,487,899.
    assert june["nav"].sum() == pytest.approx(54_951_487_899, abs=10)
