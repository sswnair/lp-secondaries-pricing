import datetime as dt
import io
import json
import urllib.error

import pandas as pd
import pytest

from secondaries import sources

GRAPH_CSV = "observation_date,SP500\n2026-12-16,6974.08\n2026-12-17,7196.60\n"
DGS10_CSV = "observation_date,DGS10\n2026-12-16,4.90\n2026-12-17,4.99\n"
API_JSON = {"observations": [{"date": "2026-12-16", "value": "6974.08"}, {"date": "2026-12-17", "value": "."}]}


class FakeWeb:
    """Answers urllib requests from a list of (url fragment, response) pairs,
    in order. A response is bytes, or an exception to raise."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.urls = []

    def __call__(self, request, timeout):
        url = request.full_url
        self.urls.append(url)
        for i, (fragment, answer) in enumerate(self.answers):
            if fragment in url:
                self.answers.pop(i)
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(f"unexpected request {url}")


def http_error(code):
    return urllib.error.HTTPError("https://example.org", code, "error", {}, io.BytesIO(b""))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)


def test_get_tries_again_after_server_errors(monkeypatch):
    web = FakeWeb([("x", http_error(503)), ("x", TimeoutError()), ("x", b"ok")])
    monkeypatch.setattr(sources, "_open", web)
    assert sources.get("https://example.org/x") == b"ok"
    assert len(web.urls) == 3


def test_get_gives_up_and_hides_the_key(monkeypatch):
    web = FakeWeb([("x", http_error(500))] * 3)
    monkeypatch.setattr(sources, "_open", web)
    with pytest.raises(ConnectionError) as err:
        sources.get("https://example.org/x?api_key=SECRET123", secret="SECRET123")
    assert "SECRET123" not in str(err.value)


def test_get_raises_other_http_errors_at_once(monkeypatch):
    web = FakeWeb([("x", http_error(404))])
    monkeypatch.setattr(sources, "_open", web)
    with pytest.raises(urllib.error.HTTPError):
        sources.get("https://example.org/x?api_key=SECRET123", secret="SECRET123")
    assert len(web.urls) == 1


def test_fred_uses_the_api_with_a_key(monkeypatch, tmp_path):
    web = FakeWeb([("api.stlouisfed.org", json.dumps(API_JSON).encode())])
    monkeypatch.setattr(sources, "_open", web)
    path = sources.fred_series("SP500", tmp_path, key="KEY1")
    # The API's '.' for a missing day becomes an empty value, as in FRED's CSV.
    assert path.read_text() == "observation_date,SP500\n2026-12-16,6974.08\n2026-12-17,\n"


def test_fred_falls_back_to_the_graph_download(monkeypatch, tmp_path):
    web = FakeWeb([("api.stlouisfed.org", http_error(500))] * 3 + [("fredgraph.csv", GRAPH_CSV.encode())])
    monkeypatch.setattr(sources, "_open", web)
    path = sources.fred_series("SP500", tmp_path, key="KEY1")
    assert path.read_text() == GRAPH_CSV


def test_fred_without_a_key_uses_the_graph(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    web = FakeWeb([("fredgraph.csv", GRAPH_CSV.encode())])
    monkeypatch.setattr(sources, "_open", web)
    sources.fred_series("SP500", tmp_path)
    assert all("api.stlouisfed.org" not in url for url in web.urls)


def test_fred_never_caches_a_page_that_is_not_fred(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    web = FakeWeb([("fredgraph.csv", b"<html>Access Denied</html>")])
    monkeypatch.setattr(sources, "_open", web)
    with pytest.raises(RuntimeError, match="could not be downloaded"):
        sources.fred_series("SP500", tmp_path)
    assert not (tmp_path / "fred" / "SP500.csv").exists()


def test_fred_reads_the_cache_first(monkeypatch, tmp_path):
    (tmp_path / "fred").mkdir()
    (tmp_path / "fred" / "SP500.csv").write_text(GRAPH_CSV)
    monkeypatch.setattr(sources, "_open", FakeWeb([]))
    assert sources.fred_series("SP500", tmp_path).read_text() == GRAPH_CSV


def one_wsib_report(asked):
    def reports(cache, refresh):
        asked.append(refresh)
        return {pd.Timestamp("2026-06-30"): cache / "wsib" / "ir063026.pdf"}
    return reports


def test_download_fetches_fred_again_and_keeps_wsib_reports(monkeypatch, tmp_path):
    # Yesterday's FRED files in the cache: a download replaces them, while
    # WSIB's reports are kept unless --refresh asks for them again.
    (tmp_path / "fred").mkdir()
    (tmp_path / "fred" / "SP500.csv").write_text("observation_date,SP500\n2026-12-16,6974.08\n")
    (tmp_path / "fred" / "DGS10.csv").write_text("observation_date,DGS10\n2026-12-16,4.90\n")
    asked = []
    monkeypatch.setattr(sources, "wsib_reports", one_wsib_report(asked))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(sources, "_open", FakeWeb([("id=SP500", GRAPH_CSV.encode()), ("id=DGS10", DGS10_CSV.encode())]))
    sources.download_all(tmp_path, log=lambda line: None)
    assert asked == [False]
    assert (tmp_path / "fred" / "SP500.csv").read_text() == GRAPH_CSV
    assert (tmp_path / "fred" / "DGS10.csv").read_text() == DGS10_CSV


def test_a_failed_fred_download_keeps_the_last_copy(monkeypatch, tmp_path):
    (tmp_path / "fred").mkdir()
    (tmp_path / "fred" / "SP500.csv").write_text(GRAPH_CSV)
    monkeypatch.setattr(sources, "wsib_reports", one_wsib_report([]))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    web = FakeWeb([("id=SP500", b"<html>Access Denied</html>"), ("id=DGS10", DGS10_CSV.encode())])
    monkeypatch.setattr(sources, "_open", web)
    with pytest.raises(RuntimeError, match="FRED SP500"):
        sources.download_all(tmp_path, log=lambda line: None)
    assert (tmp_path / "fred" / "SP500.csv").read_text() == GRAPH_CSV
    assert (tmp_path / "fred" / "DGS10.csv").read_text() == DGS10_CSV


def test_quarter_ends():
    assert sources.quarter_ends(pd.Timestamp("2026-03-31"), dt.date(2026, 12, 21)) == [
        pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-09-30")]


def test_wsib_reports_skips_missing_quarters(monkeypatch, tmp_path):
    web = FakeWeb([("ir033126", b"%PDF-1.7 march"), ("ir063026", b"%PDF-1.7 june"), ("ir093026", http_error(404))])
    monkeypatch.setattr(sources, "_open", web)
    found = sources.wsib_reports(tmp_path, first=pd.Timestamp("2026-03-31"), today=dt.date(2026, 12, 21))
    assert sorted(found) == [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")]
    assert (tmp_path / "wsib" / "ir063026.pdf").read_bytes() == b"%PDF-1.7 june"
    assert [p.name for p in sources.cached_wsib_reports(tmp_path)] == ["ir033126.pdf", "ir063026.pdf"]
