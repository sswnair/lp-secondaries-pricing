"""Downloads from public sources, cached as raw files in data/cache/.

This is the only module that touches the network. Every file is saved as the
source sends it (FRED API answers are written out in FRED's own CSV layout), and
a run reads only the cache, so a second run gives the same numbers as the first.

Sources
    WSIB    Washington State Investment Board, Private Equity Portfolio Overview
            by Strategy, one PDF per quarter (ir<mmddyy>.pdf). WSIB keeps about
            ten quarters online; older reports return 404.
    FRED    S&P 500 (SP500) and the 10-year Treasury yield (DGS10), daily.
            S&P Dow Jones Indices does not allow its index data to be
            republished, so the S&P 500 file stays in the cache and the
            repository keeps only quarterly returns worked out from it.

The Jefferies secondary market reviews and WSIB's quarterly report are read by
hand; data/market/ lists each figure with its report, page and chart.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

WSIB_URL = "https://sib.wa.gov/docs/reports/quarterly/ir{date:%m%d%y}.pdf"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
FRED_GRAPH = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
FRED_SERIES = ("SP500", "DGS10")
FIRST_QUARTER = pd.Timestamp("2023-03-31")
DEFAULT_CACHE = pathlib.Path("data/cache")
USER_AGENT = "lp-secondaries-pricing/0.1"
BROWSER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
TRIES = 3
TIMEOUT = 30
RETRY_STATUS = {429, 500, 502, 503, 504}


def _ssl_context() -> ssl.SSLContext:
    """Python from python.org on macOS has no root certificates until its
    Install Certificates script is run, so use certifi's bundle."""
    try:
        import certifi
    except ImportError:  # pragma: no cover - certifi is a dependency
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _open(request: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        return response.read()


def _hide(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def get(url: str, user_agent: str = USER_AGENT, tries: int = TRIES, timeout: float = TIMEOUT,
        secret: str | None = None, wait: float = 2.0) -> bytes:
    """The bytes at url. Timeouts, dropped connections and HTTP 429 or 5xx are
    tried again, up to `tries` times; any other HTTP error is raised at once.
    `secret` (an API key in the URL) never appears in an error message."""
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    last = None
    for attempt in range(1, tries + 1):
        try:
            return _open(request, timeout)
        except urllib.error.HTTPError as err:
            if err.code not in RETRY_STATUS:
                raise urllib.error.HTTPError(_hide(url, secret), err.code, err.reason, err.headers, None) from None
            last = f"HTTP {err.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
            last = type(err).__name__ if isinstance(err, TimeoutError) else _hide(str(err), secret)
        if attempt < tries:
            time.sleep(wait * attempt)
    raise ConnectionError(f"{_hide(url, secret)} failed after {tries} tries ({last})")


def quarter_ends(first: pd.Timestamp = FIRST_QUARTER, today: dt.date | None = None) -> list[pd.Timestamp]:
    """Every quarter end from `first` to the last one before today."""
    last = pd.Timestamp(today or dt.date.today()) - pd.offsets.QuarterEnd(1)
    return list(pd.date_range(first, last, freq="QE"))


def wsib_reports(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, first: pd.Timestamp = FIRST_QUARTER,
                 today: dt.date | None = None) -> dict[pd.Timestamp, pathlib.Path]:
    """Every WSIB quarterly report that is in the cache or online, saved as
    data/cache/wsib/ir<mmddyy>.pdf. Quarters that WSIB has not posted, or has
    taken down, are skipped."""
    folder = cache / "wsib"
    found = {}
    for quarter in quarter_ends(first, today):
        path = folder / f"ir{quarter:%m%d%y}.pdf"
        if path.exists() and not refresh:
            found[quarter] = path
            continue
        try:
            body = get(WSIB_URL.format(date=quarter))
        except urllib.error.HTTPError as err:
            if err.code in (403, 404):
                continue
            raise
        if body.startswith(b"%PDF"):
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            found[quarter] = path
        time.sleep(0.5)
    return found


def cached_wsib_reports(cache: pathlib.Path = DEFAULT_CACHE) -> list[pathlib.Path]:
    return sorted(p for p in (cache / "wsib").glob("ir*.pdf") if re.fullmatch(r"ir\d{6}", p.stem))


def _fred_csv_ok(text: str, series: str) -> bool:
    first = text.lstrip().splitlines()[0] if text.strip() else ""
    return first.replace('"', "").split(",")[-1].strip() == series and first.lower().startswith(("observation_date", "date"))


def fred_from_api(series: str, key: str, start: str = "2019-12-01") -> str:
    """A FRED series from the API, written out as FRED's CSV download is:
    observation_date,<series> with an empty value for a missing day."""
    query = urllib.parse.urlencode({"series_id": series, "api_key": key, "file_type": "json",
                                    "observation_start": start})
    body = get(f"{FRED_API}?{query}", secret=key)
    data = json.loads(body)
    lines = [f"observation_date,{series}"]
    for obs in data.get("observations", []):
        value = obs.get("value", ".")
        lines.append(f"{obs['date']},{'' if value == '.' else value}")
    return "\n".join(lines) + "\n"


def fred_series(series: str, cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, key: str | None = None) -> pathlib.Path:
    """A daily FRED series saved as data/cache/fred/<series>.csv.

    With an API key (argument or FRED_API_KEY) the API is used first and the
    graph download is the fallback; without one, the graph download only.
    Nothing is saved unless it reads as a FRED file for that series."""
    path = cache / "fred" / f"{series}.csv"
    if path.exists() and not refresh:
        return path
    key = key or os.environ.get("FRED_API_KEY") or None
    errors = []
    text = None
    if key:
        try:
            text = fred_from_api(series, key)
        except Exception as err:  # noqa: BLE001 - fall back to the graph download
            errors.append(f"API: {_hide(str(err), key)}")
    if text is None or not _fred_csv_ok(text, series):
        try:
            text = get(FRED_GRAPH.format(series=series), user_agent=BROWSER_AGENT).decode("utf-8")
        except Exception as err:  # noqa: BLE001 - reported below
            errors.append(f"graph download: {err}")
            text = None
    if text is None or not _fred_csv_ok(text, series):
        raise RuntimeError(f"FRED {series} could not be downloaded: " + "; ".join(errors or ["not a FRED CSV file"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def download_all(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, log=print) -> None:
    """Fetches every source into the cache and says what it found.

    The FRED series change every day, so they are always downloaded again,
    and one that fails keeps its last copy. A WSIB report does not change
    once it is posted, so it is downloaded again only with refresh. A source
    that fails does not stop the others; the failures are listed at the end."""
    failed = []
    try:
        reports = wsib_reports(cache, refresh)
        if not reports:
            raise RuntimeError("no reports found")
        quarters = sorted(reports)
        log(f"WSIB: {len(reports)} quarterly reports, {quarters[0]:%b %Y} to {quarters[-1]:%b %Y}")
    except Exception as err:  # noqa: BLE001 - report every failure, then stop
        failed.append(f"WSIB: {err}")
        log(f"WSIB: failed ({err})")
    for series in FRED_SERIES:
        try:
            path = fred_series(series, cache, refresh=True)
            log(f"FRED {series}: saved to {path}")
        except Exception as err:  # noqa: BLE001
            failed.append(f"FRED {series}: {err}")
            log(f"FRED {series}: failed ({err})")
    if failed:
        raise RuntimeError("some downloads failed:\n  " + "\n  ".join(failed))
