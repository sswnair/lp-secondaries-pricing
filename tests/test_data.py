import math

import pandas as pd
import pytest

from secondaries import data


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _cache(tmp_path):
    _write(tmp_path / "fred" / "SP500.csv",
           "observation_date,SP500\n2026-03-31,100\n2026-06-30,110\n2026-07-03,\n2026-09-30,99\n2026-12-16,121\n2026-12-17,104.5\n")
    _write(tmp_path / "fred" / "DGS10.csv",
           "observation_date,DGS10\n2026-03-31,4.30\n2026-06-30,4.44\n2026-09-30,5.29\n2026-12-17,4.99\n")
    return tmp_path


def test_read_fred_csv_drops_missing_days(tmp_path):
    cache = _cache(tmp_path)
    sp = data.read_fred_csv(cache / "fred" / "SP500.csv", "SP500")
    assert len(sp) == 5 and pd.Timestamp("2026-07-03") not in sp.index
    with pytest.raises(ValueError):
        data.read_fred_csv(cache / "fred" / "SP500.csv", "DGS10")


def test_value_on_takes_the_last_value_before():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-06-29", "2026-07-01"]), name="x")
    assert data.value_on(s, pd.Timestamp("2026-06-30")) == 1.0
    with pytest.raises(ValueError):
        data.value_on(s, pd.Timestamp("2026-01-01"))


def test_market_from_cache_by_hand(tmp_path):
    market = data.market_from_cache(_cache(tmp_path), pd.Timestamp("2026-06-30"))
    assert market.pricing_date == pd.Timestamp("2026-12-17")
    # 104.5 / 110 - 1 = -0.05
    assert market.sp500_since == pytest.approx(-0.05)
    assert market.dgs10 == 4.99
    # Full quarters only, up to September: Q2 110 / 100 - 1 = 10%, Q3 99 / 110 - 1 = -10%.
    q = market.quarterly
    assert list(q.index) == [pd.Timestamp("2026-06-30"), pd.Timestamp("2026-09-30")]
    assert q["sp500_return"].tolist() == pytest.approx([0.10, -0.10])
    assert q["dgs10"].tolist() == [4.44, 5.29]
    # Daily path since the reference date: 99/110 - 1, 121/110 - 1, 104.5/110 - 1.
    assert market.daily["sp500_since"].tolist() == pytest.approx([-0.1, 0.1, -0.05])


def test_market_needs_a_later_pricing_date(tmp_path):
    with pytest.raises(ValueError, match="after the reference date"):
        data.market_from_cache(_cache(tmp_path), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-06-30"))


def test_sample_round_trip(tmp_path):
    cache = _cache(tmp_path / "cache")
    data.write_sample(cache, tmp_path / "sample", pd.Timestamp("2026-06-30"))
    market = data.market_from_sample(tmp_path / "sample", pd.Timestamp("2026-06-30"))
    assert market.source == "sample" and market.daily is None
    assert market.sp500_since == pytest.approx(-0.05)
    with pytest.raises(ValueError, match="make_sample"):
        data.market_from_sample(tmp_path / "sample", pd.Timestamp("2026-09-30"))


def test_load_dataset_from_the_repository_sample():
    import pathlib
    root = pathlib.Path(__file__).parents[1] / "data"
    ds = data.load_dataset(sample=True, data=root)
    assert ds.market.reference_date == pd.Timestamp("2026-06-30")
    assert ds.fact("assumed_return") == 0.0725
    assert ds.fact("pe_share") == 0.276
    with pytest.raises(KeyError):
        ds.fact("nothing")
    buyout = ds.jefferies[(ds.jefferies["measure"] == "price") & (ds.jefferies["strategy"] == "buyout")]
    assert buyout.loc[buyout["period"] == "H1 2026", "value"].item() == 0.91
    assert not math.isnan(ds.market.dgs10)


def test_a_newer_wsib_report_in_the_cache_joins_the_panel(tmp_path, monkeypatch):
    """After a download, a report for a quarter past the panel's last one is read
    and added, so the run values the funds as of the newest report."""
    import pathlib
    import sys
    import types
    from secondaries import wsib
    root = pathlib.Path(__file__).parents[1] / "data"
    panel = wsib.read_panel(root / "wsib" / "panel.csv")
    (tmp_path / "wsib").mkdir()
    for name in ("ir063026.pdf", "ir093026.pdf"):
        (tmp_path / "wsib" / name).write_bytes(b"%PDF-1.7")
    assert [p.name for p in data.newer_reports(panel, tmp_path)] == ["ir093026.pdf"]
    september = panel[panel["quarter"] == "2026-06-30"].assign(quarter=pd.Timestamp("2026-09-30"))
    summary = pd.DataFrame([{"quarter": pd.Timestamp("2026-09-30"), "funds": len(september)}])
    monkeypatch.setattr(data.wsib, "build_panel", lambda paths: (september, summary))
    monkeypatch.setitem(sys.modules, "pdfplumber", types.ModuleType("pdfplumber"))
    notes = []
    extended = data.extend_panel(panel, tmp_path, notes)
    assert extended["quarter"].max() == pd.Timestamp("2026-09-30") and len(extended) == len(panel) + len(september)
    assert "September 30, 2026" in notes[0]
    # Without pdfplumber the stored panel is used and the run says why.
    monkeypatch.setitem(sys.modules, "pdfplumber", None)
    notes = []
    assert data.extend_panel(panel, tmp_path, notes) is panel
    assert "pdfplumber" in notes[0]
