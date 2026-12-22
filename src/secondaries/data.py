"""Loads everything a run needs: the WSIB panel, the hand-entered market
figures and the market data, from the cache (FRED downloads) or from the
sample in data/sample/.

S&P 500 levels are never written to the repository or the outputs; only
returns worked out from them are (see sources.py).
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pandas as pd

from . import wsib

DATA = pathlib.Path("data")


@dataclasses.dataclass
class Market:
    """Market inputs for a run.

    quarterly       S&P 500 price return in each calendar quarter (fraction) and
                    the 10-year Treasury yield at the quarter end (percent)
    pricing_date    the day the funds are valued
    reference_date  the date of the NAVs being bought (the last WSIB report)
    sp500_since     S&P 500 price return from the reference date to the pricing date
    dgs10           10-year Treasury yield on the pricing date (percent)
    daily           S&P 500 return since the reference date for each day, and
                    the 10-year yield (only when the FRED files are in the cache)
    source          'cache' or 'sample'
    """

    quarterly: pd.DataFrame
    pricing_date: pd.Timestamp
    reference_date: pd.Timestamp
    sp500_since: float
    dgs10: float
    daily: pd.DataFrame | None
    source: str


@dataclasses.dataclass
class Dataset:
    panel: pd.DataFrame
    jefferies: pd.DataFrame
    context: pd.DataFrame
    market: Market
    notes: list = dataclasses.field(default_factory=list)

    def fact(self, measure: str) -> float:
        row = self.context[self.context["measure"] == measure]
        if row.empty:
            raise KeyError(f"{measure} is not in data/market/wsib_context.csv")
        return float(row["value"].iloc[0])


def read_fred_csv(path: pathlib.Path, series: str) -> pd.Series:
    """A FRED CSV download as a float series by date, without missing days."""
    frame = pd.read_csv(path)
    date_col = frame.columns[0]
    if series not in frame.columns:
        raise ValueError(f"{path} has no {series} column")
    values = pd.to_numeric(frame[series], errors="coerce")
    out = pd.Series(values.to_numpy(), index=pd.to_datetime(frame[date_col]), name=series).dropna()
    if out.empty:
        raise ValueError(f"{path} has no values")
    return out.sort_index()


def value_on(series: pd.Series, date: pd.Timestamp) -> float:
    """The last value on or before `date`."""
    part = series[series.index <= date]
    if part.empty:
        raise ValueError(f"{series.name} has no value on or before {date:%Y-%m-%d}")
    return float(part.iloc[-1])


def quarterly_market(sp500: pd.Series, dgs10: pd.Series, through: pd.Timestamp) -> pd.DataFrame:
    """S&P 500 price return in each full calendar quarter up to `through`, and
    the 10-year yield on the last day of each quarter."""
    closes = sp500.resample("QE").last()
    returns = closes.pct_change()
    yields = dgs10.resample("QE").last()
    frame = pd.DataFrame({"sp500_return": returns, "dgs10": yields.reindex(returns.index)})
    frame.index.name = "quarter_end"
    return frame[frame.index <= through].dropna(subset=["sp500_return"])


def market_from_cache(cache: pathlib.Path, reference_date: pd.Timestamp, pricing_date: pd.Timestamp | None = None) -> Market:
    """Market inputs from the FRED files in the cache. The pricing date is the
    last day with an S&P 500 close unless given."""
    sp500 = read_fred_csv(cache / "fred" / "SP500.csv", "SP500")
    dgs10 = read_fred_csv(cache / "fred" / "DGS10.csv", "DGS10")
    pricing_date = pd.Timestamp(pricing_date) if pricing_date is not None else sp500.index.max()
    if pricing_date <= reference_date:
        raise ValueError("the pricing date must come after the reference date")
    base = value_on(sp500, reference_date)
    last_full_quarter = pricing_date - pd.offsets.QuarterEnd(1) if not pricing_date.is_quarter_end else pricing_date
    daily = sp500[(sp500.index > reference_date) & (sp500.index <= pricing_date)]
    daily = pd.DataFrame({"sp500_since": daily / base - 1,
                          "dgs10": dgs10.reindex(daily.index).ffill()})
    return Market(quarterly=quarterly_market(sp500, dgs10, last_full_quarter), pricing_date=pricing_date,
                  reference_date=reference_date, sp500_since=value_on(sp500, pricing_date) / base - 1,
                  dgs10=value_on(dgs10, pricing_date), daily=daily, source="cache")


def market_from_sample(folder: pathlib.Path, reference_date: pd.Timestamp) -> Market:
    """Market inputs from data/sample/: quarterly returns and yields, and one
    pricing day."""
    quarterly = pd.read_csv(folder / "market_quarterly.csv", parse_dates=["quarter_end"]).set_index("quarter_end")
    day = pd.read_csv(folder / "pricing_day.csv", parse_dates=["pricing_date", "reference_date"]).iloc[0]
    if pd.Timestamp(day["reference_date"]) != reference_date:
        raise ValueError(f"the sample was made for reference date {day['reference_date']:%Y-%m-%d}, "
                         f"but the panel ends on {reference_date:%Y-%m-%d}; run scripts/make_sample.py")
    return Market(quarterly=quarterly, pricing_date=pd.Timestamp(day["pricing_date"]), reference_date=reference_date,
                  sp500_since=float(day["sp500_since"]), dgs10=float(day["dgs10"]), daily=None, source="sample")


def load_jefferies(path: pathlib.Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["as_of"])
    frame["value"] = frame["value"].astype(float)
    return frame


def load_context(path: pathlib.Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["as_of"] = pd.to_datetime(frame["as_of"])
    frame["value"] = frame["value"].astype(float)
    return frame


def newer_reports(panel: pd.DataFrame, cache: pathlib.Path) -> list[pathlib.Path]:
    """WSIB reports in the cache for quarters after the panel's last one."""
    from . import sources

    last = panel["quarter"].max()
    return [p for p in sources.cached_wsib_reports(cache) if pd.to_datetime(p.stem[2:], format="%m%d%y") > last]


def extend_panel(panel: pd.DataFrame, cache: pathlib.Path, notes: list) -> pd.DataFrame:
    """The panel with any newer WSIB report from the cache added, so that a run
    after `secondaries download` uses the latest quarter. Reading the PDFs needs
    pdfplumber; without it the run says so and uses the stored panel."""
    newer = newer_reports(panel, cache)
    if not newer:
        return panel
    try:
        import pdfplumber  # noqa: F401
    except ImportError:
        notes.append(f"{len(newer)} newer WSIB report(s) in the cache ({', '.join(p.name for p in newer)}) were not read: "
                     "install pdfplumber with pip install -e '.[pdf]', or run `secondaries panel`.")
        return panel
    added, summary = wsib.build_panel(newer)
    for row in summary.itertuples():
        notes.append(f"Added WSIB's {row.quarter:%B %d, %Y} report from the cache: {row.funds} funds, every subtotal reconciled.")
    return pd.concat([panel, added], ignore_index=True)


def load_dataset(sample: bool = False, cache: pathlib.Path = DATA / "cache", data: pathlib.Path = DATA,
                 pricing_date: pd.Timestamp | None = None) -> Dataset:
    """Everything for a run. With sample=True no network files are needed and
    the stored panel is used as it is. Otherwise any newer WSIB report in the
    cache is added to the panel, and the market data runs to the last FRED close."""
    panel = wsib.read_panel(data / "wsib" / "panel.csv")
    notes = []
    if sample:
        market = market_from_sample(data / "sample", panel["quarter"].max())
    else:
        missing = [p for p in (cache / "fred" / "SP500.csv", cache / "fred" / "DGS10.csv") if not p.exists()]
        if missing:
            raise SystemExit(f"{missing[0]} is missing: run `secondaries download` first, or use --sample")
        panel = extend_panel(panel, cache, notes)
        market = market_from_cache(cache, panel["quarter"].max(), pricing_date)
    return Dataset(panel=panel, jefferies=load_jefferies(data / "market" / "jefferies.csv"),
                   context=load_context(data / "market" / "wsib_context.csv"), market=market, notes=notes)


def write_sample(cache: pathlib.Path, folder: pathlib.Path, reference_date: pd.Timestamp,
                 pricing_date: pd.Timestamp | None = None) -> None:
    """Writes data/sample/ from the cached FRED files: quarterly S&P 500
    returns (rounded to six decimals) and 10-year yields, and one pricing day.
    No index levels are written."""
    market = market_from_cache(cache, reference_date, pricing_date)
    folder.mkdir(parents=True, exist_ok=True)
    q = market.quarterly[market.quarterly.index >= pd.Timestamp("2021-12-31")].copy()
    q["sp500_return"] = q["sp500_return"].round(6)
    q.to_csv(folder / "market_quarterly.csv")
    pd.DataFrame([{"pricing_date": market.pricing_date.date(), "reference_date": reference_date.date(),
                   "sp500_since": round(market.sp500_since, 6), "dgs10": market.dgs10}]).to_csv(folder / "pricing_day.csv", index=False)


def treasury_on(market: Market, date: pd.Timestamp) -> float:
    """10-year yield (percent) at a quarter end, from the quarterly table."""
    q = market.quarterly
    if date in q.index and np.isfinite(q.loc[date, "dgs10"]):
        return float(q.loc[date, "dgs10"])
    return float("nan")
