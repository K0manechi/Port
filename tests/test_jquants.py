import json

import pytest

from moat.config import Config
from moat.jquants import JQuants, JQuantsError, cached_bars_window, cached_fins


class FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)


def _cfg(tmp_path):
    return Config(data_dir=str(tmp_path), request_pause_s=0.0)


def test_pagination_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr("moat.jquants.time.sleep", lambda s: None)
    s = FakeSession([FakeResp(429, {}),
                     FakeResp(200, {"data": [{"a": 1}], "pagination_key": "k1"}),
                     FakeResp(200, {"data": [{"a": 2}]})])
    c = JQuants("key", _cfg(tmp_path), session=s)
    assert c.fins_summary("72030") == [{"a": 1}, {"a": 2}]
    assert s.headers["x-api-key"] == "key"
    assert s.calls[-1][1]["pagination_key"] == "k1"
    assert s.calls[0][0].endswith("/v2/fins/summary")


def test_auth_error_is_clear(tmp_path):
    s = FakeSession([FakeResp(403, {"message": "plan"})])
    c = JQuants("key", _cfg(tmp_path), session=s)
    with pytest.raises(JQuantsError, match="plan covers"):
        c.master("2026-11-26")


def test_fins_cache_avoids_second_download(tmp_path, monkeypatch):
    monkeypatch.setattr("moat.jquants.time.sleep", lambda s: None)
    s = FakeSession([FakeResp(200, {"data": [{"Code": "72030"}]})])
    cfg = _cfg(tmp_path)
    c = JQuants("key", cfg, session=s)
    assert cached_fins(cfg, ["72030"], c) == [{"Code": "72030"}]
    assert cached_fins(cfg, ["72030"], None) == [{"Code": "72030"}]  # offline, from disk
    assert len(s.calls) == 1


def test_bars_window_skips_weekends_and_holidays(tmp_path, monkeypatch):
    monkeypatch.setattr("moat.jquants.time.sleep", lambda s: None)

    class Client:
        def __init__(self):
            self.days = []

        def bars_daily(self, d):
            self.days.append(d)
            return [] if d in ("2020-01-01", "2020-01-02") else [{"Date": d, "Code": "72030"}]

    c = Client()
    cfg = _cfg(tmp_path)
    out = cached_bars_window(cfg, "2020-01-03", 2, c)  # Fri
    assert [r["Date"] for r in out] == ["2020-01-03", "2019-12-31"]
    assert "2020-01-01" in c.days  # holiday asked once, came back empty
    c.days.clear()
    cached_bars_window(cfg, "2020-01-03", 2, c)
    assert c.days == []  # second run: all from cache, holidays included


def test_fins_cache_older_than_asof_is_downloaded_again(tmp_path, monkeypatch):
    import datetime as dt
    import os

    from moat.jquants import fins_fetched_before
    monkeypatch.setattr("moat.jquants.time.sleep", lambda s: None)
    cfg = _cfg(tmp_path)
    s = FakeSession([FakeResp(200, {"data": [{"Code": "72030", "v": "old"}]}),
                     FakeResp(200, {"data": [{"Code": "72030", "v": "new"}]})])
    c = JQuants("key", cfg, session=s)
    today = dt.date.today()
    first, later = (today - dt.timedelta(days=200)).isoformat(), (today - dt.timedelta(days=5)).isoformat()
    cached_fins(cfg, ["72030"], c, asof=first)
    path = tmp_path / "raw" / "fins_summary" / "72030.json"
    t = dt.datetime.fromisoformat(first + "T18:00").timestamp()
    os.utime(path, (t, t))                         # downloaded on the first screen date
    assert fins_fetched_before(cfg, ["72030"], first) == []
    assert fins_fetched_before(cfg, ["72030"], later) == ["72030"]
    # offline: served as is (screen and portfolio warn instead)
    assert cached_fins(cfg, ["72030"], None, asof=later)[0]["v"] == "old"
    # fetch for the later date: downloaded again, once
    assert cached_fins(cfg, ["72030"], c, asof=later)[0]["v"] == "new"
    assert cached_fins(cfg, ["72030"], c, asof=later)[0]["v"] == "new"
    assert len(s.calls) == 2
    assert fins_fetched_before(cfg, ["72030"], later) == []


def test_dropped_connections_are_retried_then_reported(tmp_path, monkeypatch):
    import requests

    class Flaky(FakeSession):
        def get(self, url, params=None, timeout=None):
            r = self.responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

    monkeypatch.setattr("moat.jquants.time.sleep", lambda s: None)
    s = Flaky([requests.ConnectionError("reset"), FakeResp(200, {"data": [{"a": 1}]})])
    assert JQuants("key", _cfg(tmp_path), session=s).master("2026-11-26") == [{"a": 1}]
    cfg = Config(data_dir=str(tmp_path), max_retries=2)
    s = Flaky([requests.Timeout("slow"), requests.Timeout("slow")])
    with pytest.raises(JQuantsError, match="no answer after 2 tries: Timeout"):
        JQuants("key", cfg, session=s).master("2026-11-26")


def test_cache_writes_leave_no_half_file(tmp_path, monkeypatch):
    from moat.cache import write_atomic
    target = tmp_path / "x" / "doc.zip"
    write_atomic(target, b"whole")

    def cut_off(src, dst):  # the process dies between writing and renaming
        raise KeyboardInterrupt

    monkeypatch.setattr("moat.cache.os.replace", cut_off)
    with pytest.raises(KeyboardInterrupt):
        write_atomic(target, b"replacement")
    assert target.read_bytes() == b"whole"                            # old file untouched
    assert [p.name for p in target.parent.iterdir()] == ["doc.zip"]   # no temp file left
