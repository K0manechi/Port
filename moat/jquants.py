"""J-Quants API V2 client and local cache.

Endpoints used (V2, `x-api-key` header):
  /v2/equities/master       listed companies, market segment, 33-sector code
  /v2/fins/summary          決算短信 summary figures, one row per disclosure
  /v2/equities/bars/daily   daily prices and traded value

Raw JSON is cached under data/raw/ so the screen can be re-run offline with
different thresholds. Field names follow the V2 docs (short names such as
Sales, OP, NP, TA, ShEq, EqAR, CFO, CFI, CashEq, Mkt, S33, Va).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Iterable

import requests

from .cache import write_atomic
from .config import Config


class JQuantsError(RuntimeError):
    pass


class JQuants:
    def __init__(self, api_key: str, cfg: Config, session: requests.Session | None = None):
        if not api_key:
            raise JQuantsError("JQUANTS_API_KEY is empty. Get a key from the J-Quants dashboard.")
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.update({"x-api-key": api_key})

    def _get(self, path: str, params: dict) -> list[dict]:
        """GET with pagination, and backoff on 429 / 5xx and on dropped connections or timeouts."""
        url = self.cfg.base_url.rstrip("/") + path
        out: list[dict] = []
        params = dict(params)
        while True:
            resp, error = None, None
            for attempt in range(self.cfg.max_retries):
                if attempt:
                    time.sleep(min(60.0, 2.0 ** (attempt - 1)))
                try:
                    resp = self.session.get(url, params=params, timeout=60)
                except requests.RequestException as e:
                    resp, error = None, e
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    continue
                break
            if resp is None:
                raise JQuantsError(f"{path}: no answer after {self.cfg.max_retries} tries: "
                                   f"{type(error).__name__}: {error}")
            if resp.status_code in (401, 403):
                raise JQuantsError(
                    f"{path}: HTTP {resp.status_code}. Check the API key, and that your "
                    f"plan covers this endpoint and date range. Body: {resp.text[:300]}")
            if resp.status_code != 200:
                raise JQuantsError(f"{path} {params}: HTTP {resp.status_code}: {resp.text[:300]}")
            body = resp.json()
            out.extend(body.get("data", []))
            key = body.get("pagination_key")
            if not key:
                return out
            params["pagination_key"] = key
            time.sleep(self.cfg.request_pause_s)

    def master(self, date: str) -> list[dict]:
        return self._get("/v2/equities/master", {"date": date})

    def fins_summary(self, code: str) -> list[dict]:
        return self._get("/v2/fins/summary", {"code": code})

    def bars_daily(self, date: str) -> list[dict]:
        return self._get("/v2/equities/bars/daily", {"date": date})

    def bars_range(self, code: str, start: str, end: str) -> list[dict]:
        return self._get("/v2/equities/bars/daily", {"code": code, "from": start, "to": end})


# ---------------------------------------------------------------- cache

def _raw(cfg: Config, *parts: str) -> Path:
    p = Path(cfg.data_dir, "raw", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load(path: Path) -> list[dict] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save(path: Path, records: list[dict]) -> None:
    write_atomic(path, json.dumps(records, ensure_ascii=False))


def cached_master(cfg: Config, date: str, client: JQuants | None = None) -> list[dict]:
    path = _raw(cfg, "master", f"{date}.json")
    recs = _load(path)
    if recs is None:
        if client is None:
            raise FileNotFoundError(f"{path} missing. Run `python -m moat fetch --asof {date}` first.")
        recs = client.master(date)
        _save(path, recs)
    return recs


def _fetched_before(path: Path, asof: str | None) -> bool:
    """True if the cached file was downloaded on a day before asof, so it can't
    hold what was disclosed between that download and asof."""
    if asof is None or not path.exists():
        return False
    return dt.date.fromtimestamp(path.stat().st_mtime) < dt.date.fromisoformat(asof)


def fins_fetched_before(cfg: Config, codes: Iterable[str], asof: str) -> list[str]:
    """Codes whose cached fins/summary is older than asof (screen it and you miss
    every 決算短信 since the download)."""
    return [c for c in codes if _fetched_before(Path(cfg.data_dir, "raw", "fins_summary", f"{c}.json"), asof)]


def cached_fins(cfg: Config, codes: Iterable[str], client: JQuants | None = None,
                refresh: bool = False, progress: bool = False, asof: str | None = None) -> list[dict]:
    """fins/summary for each code. One request per company, full history.

    With a client and asof, a cache downloaded before asof is downloaded again.
    """
    out: list[dict] = []
    codes = list(codes)
    missing: list[str] = []
    for i, code in enumerate(codes):
        path = _raw(cfg, "fins_summary", f"{code}.json")
        stale = client is not None and _fetched_before(path, asof)
        recs = None if refresh or stale else _load(path)
        if recs is None:
            if client is None:
                missing.append(code)
                continue
            recs = client.fins_summary(code)
            _save(path, recs)
            time.sleep(cfg.request_pause_s)
            if progress and (i + 1) % 50 == 0:
                print(f"  fins/summary {i + 1}/{len(codes)}")
        out.extend(recs)
    if missing:
        print(f"warning: no cached fins/summary for {len(missing)} codes (e.g. {missing[:5]}). "
              f"Run fetch to download them.")
    return out


def cached_bars_window(cfg: Config, asof: str, n_days: int,
                       client: JQuants | None = None) -> list[dict]:
    """Daily bars for the last n_days trading days on or before asof.

    Walks back one calendar day at a time. Holidays come back empty and are
    cached as [] so they aren't fetched again.
    """
    day = dt.date.fromisoformat(asof)
    out: list[dict] = []
    got = 0
    tries = 0
    while got < n_days and tries < n_days * 2 + 15:
        tries += 1
        if day.weekday() < 5:
            ds = day.isoformat()
            path = _raw(cfg, "bars", f"{ds}.json")
            recs = _load(path)
            if recs is None and client is not None:
                recs = client.bars_daily(ds)
                # An empty answer for a recent day may only mean "not published
                # yet", so cache empties only for days at least a week old.
                if recs or day < dt.date.today() - dt.timedelta(days=7):
                    _save(path, recs)
                time.sleep(cfg.request_pause_s)
            if recs:
                out.extend(recs)
                got += 1
        day -= dt.timedelta(days=1)
    if got < n_days:
        print(f"warning: only {got} of {n_days} trading days of prices found before {asof}.")
    return out


def cached_bars_range(cfg: Config, codes: Iterable[str], start: str, end: str,
                      client: JQuants | None = None) -> list[dict]:
    """Price history per code (Phase 3 correlation). One request per code, cached."""
    out: list[dict] = []
    for code in codes:
        path = _raw(cfg, "bars_hist", f"{code}_{start}_{end}.json")
        recs = _load(path)
        if recs is None and client is not None:
            recs = client.bars_range(code, start, end)
            _save(path, recs)
            time.sleep(cfg.request_pause_s)
        out.extend(recs or [])
    return out


def api_key_from_env() -> str:
    return os.environ.get("JQUANTS_API_KEY", "").strip()
