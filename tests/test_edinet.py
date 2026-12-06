import dataclasses
import json

import pytest

from moat.config import Config
from moat.demo import FakeEdinet
from moat.edinet import Edinet, EdinetError, cached_document_lists, latest_yuho


def _rec(code, doc, date, doc_type="120", withdrawn="0", csv="1"):
    return {"secCode": code, "docID": doc, "filerName": "x", "docTypeCode": doc_type,
            "periodEnd": "2026-03-31", "submitDateTime": f"{date} 15:00",
            "withdrawalStatus": withdrawn, "csvFlag": csv, "xbrlFlag": "1"}


def test_latest_yuho_picks_the_right_filing():
    recs = [
        _rec("10010", "OLD", "2025-06-26"),
        _rec("10010", "NEW", "2026-06-25"),
        _rec("10010", "WDRN", "2026-09-01", withdrawn="1"),   # withdrawn
        _rec("10010", "LATE", "2026-11-26"),                  # on the screen date: not yet usable
        _rec("10010", "QTR", "2026-08-10", doc_type="140"),   # not a 有報
        _rec("99990", "OTHER", "2026-06-25"),                 # not a candidate
        _rec("20010", "NOCSV", "2026-06-20", csv="0"),
    ]
    f = latest_yuho(recs, ["10010", "20010"], "2026-11-26")
    got = dict(zip(f["code"], f["doc_id"]))
    assert got == {"10010": "NEW", "20010": "NOCSV"}
    assert f.set_index("code").loc["20010", "csv"] == False  # noqa: E712


def test_daily_lists_are_cached_and_filtered(tmp_path):
    cfg = Config(data_dir=str(tmp_path), edinet_pause_s=0.0, edinet_lookback_days=10)
    fake = FakeEdinet({"2020-01-06": [_rec("10010", "A", "2020-01-06"),
                                      _rec("10010", "Q", "2020-01-06", doc_type="140")]}, {})
    calls = []
    fake.documents = lambda d, _f=fake.documents: calls.append(d) or _f(d)
    out = cached_document_lists(cfg, "2020-01-10", fake)
    assert [r["docID"] for r in out] == ["A"]          # only 有報
    assert all(d < "2020-01-10" for d in calls)         # never the screen date itself
    n = len(calls)
    assert cached_document_lists(cfg, "2020-01-10", fake) == out
    assert len(calls) == n                               # second run: all from disk
    assert cached_document_lists(cfg, "2020-01-10", None) == out  # offline


def test_recent_lists_are_not_frozen(tmp_path):
    import datetime as dt
    cfg = Config(data_dir=str(tmp_path), edinet_pause_s=0.0, edinet_lookback_days=3)
    today = dt.date.today()
    fake = FakeEdinet({}, {})
    cached_document_lists(cfg, today.isoformat(), fake)
    assert not list((tmp_path / "raw" / "edinet" / "list").glob("*.json"))


class _Resp:
    def __init__(self, status=200, body=None, ctype="application/json", content=b""):
        self.status_code = status
        self._body = body or {}
        self.headers = {"Content-Type": ctype}
        self.text = json.dumps(self._body)
        self.content = content

    def json(self):
        return self._body


class _Session:
    def __init__(self, resp):
        self.resp = resp
        self.params = None

    def get(self, url, params=None, timeout=None):
        self.url, self.params = url, params
        return self.resp


def test_client_sends_key_and_reports_errors():
    cfg = dataclasses.replace(Config(), max_retries=1)
    s = _Session(_Resp(body={"metadata": {"status": "200"}, "results": [{"docID": "S1"}]}))
    assert Edinet("k", cfg, s).documents("2026-06-25") == [{"docID": "S1"}]
    assert s.params["Subscription-Key"] == "k" and s.params["type"] == 2
    assert s.url.endswith("/api/v2/documents.json")

    s = _Session(_Resp(body={"metadata": {"status": "401", "message": "Access denied"}}))
    with pytest.raises(EdinetError, match="401"):
        Edinet("k", cfg, s).documents("2026-06-25")

    s = _Session(_Resp(body={"metadata": {"status": "404"}}, ctype="application/json; charset=utf-8"))
    with pytest.raises(EdinetError):
        Edinet("k", cfg, s).document("S1", 5)

    s = _Session(_Resp(ctype="application/octet-stream", content=b"PK.."))
    assert Edinet("k", cfg, s).document("S1", 5) == b"PK.."
    with pytest.raises(EdinetError, match="EDINET_API_KEY"):
        Edinet("", cfg, s)


class _NetResp:
    def __init__(self, status, body=None, ctype="application/json"):
        self.status_code, self._body = status, body or {}
        self.headers = {"Content-Type": ctype}
        self.text = json.dumps(self._body)
        self.content = b""

    def json(self):
        return self._body


class _NetSession:
    """Each answer is a response or an exception to raise."""

    def __init__(self, answers):
        self.answers = list(answers)

    def get(self, url, params=None, timeout=None):
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def test_dropped_connections_are_retried(monkeypatch):
    import requests
    monkeypatch.setattr("moat.edinet.time.sleep", lambda s: None)
    ok = _NetResp(200, {"metadata": {"status": "200"}, "results": [{"docID": "A"}]})
    s = _NetSession([requests.ConnectionError("reset"), requests.Timeout("slow"), ok])
    assert Edinet("SECRETKEY", Config(), session=s).documents("2026-06-25") == [{"docID": "A"}]


def test_the_key_never_shows_in_an_error(monkeypatch):
    import requests
    monkeypatch.setattr("moat.edinet.time.sleep", lambda s: None)
    cfg = Config(max_retries=2)
    leak = requests.ConnectionError("Max retries exceeded with url: /api/v2/documents.json"
                                    "?date=2026-06-25&type=2&Subscription-Key=SECRETKEY")
    with pytest.raises(EdinetError) as e:
        Edinet("SECRETKEY", cfg, session=_NetSession([leak, leak])).documents("2026-06-25")
    assert "SECRETKEY" not in str(e.value) and "***" in str(e.value) and "2 tries" in str(e.value)
    echo = _NetResp(400, {"message": "bad request for Subscription-Key=SECRETKEY"})
    with pytest.raises(EdinetError) as e:
        Edinet("SECRETKEY", cfg, session=_NetSession([echo])).documents("2026-06-25")
    assert "SECRETKEY" not in str(e.value)
