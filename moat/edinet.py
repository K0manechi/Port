"""EDINET API v2: find each company's latest 有価証券報告書 and download it.

EDINET has no "search by company" call, so the index is built from the
daily document lists (書類一覧 API, type=2). Each day is one request and is
cached under data/raw/edinet/list/, so after the first run only new days
are fetched.

Documents (書類取得 API):
  type=5  CSV converted from the XBRL (UTF-16, tab separated), in a ZIP
  type=1  the XBRL original, in a ZIP (used if a filing has no CSV)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from .cache import write_atomic
from .config import Config
from .fundamentals import norm_code

YUHO = "120"  # docTypeCode for 有価証券報告書


class EdinetError(RuntimeError):
    pass


class Edinet:
    def __init__(self, api_key: str, cfg: Config, session: requests.Session | None = None):
        if not api_key:
            raise EdinetError("EDINET_API_KEY is empty. Register for a free key on the EDINET site.")
        self.key = api_key
        self.cfg = cfg
        self.session = session or requests.Session()

    def _scrub(self, text: str) -> str:
        """EDINET takes the key in the URL, and requests puts the URL in its error
        messages. Keep the key out of anything that gets printed."""
        return text.replace(self.key, "***")

    def _get(self, path: str, params: dict) -> requests.Response:
        """GET with backoff on 429 / 5xx and on dropped connections or timeouts."""
        url = self.cfg.edinet_url.rstrip("/") + path
        params = dict(params, **{"Subscription-Key": self.key})
        resp, error = None, None
        for attempt in range(self.cfg.max_retries):
            if attempt:
                time.sleep(min(60.0, 2.0 ** (attempt - 1)))
            try:
                resp = self.session.get(url, params=params, timeout=120)
            except requests.RequestException as e:
                resp, error = None, e
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                continue
            break
        if resp is None:
            raise EdinetError(self._scrub(
                f"{path}: no answer after {self.cfg.max_retries} tries: {type(error).__name__}: {error}"))
        if resp.status_code != 200:
            raise EdinetError(self._scrub(f"{path}: HTTP {resp.status_code}: {resp.text[:300]}"))
        return resp

    def documents(self, date: str) -> list[dict]:
        body = self._get("/documents.json", {"date": date, "type": 2}).json()
        status = str(body.get("metadata", {}).get("status", "200"))
        if status != "200":
            raise EdinetError(self._scrub(f"documents.json {date}: {body.get('metadata')}"))
        return body.get("results") or []

    def document(self, doc_id: str, kind: int) -> bytes:
        resp = self._get(f"/documents/{doc_id}", {"type": kind})
        ctype = resp.headers.get("Content-Type", "")
        if "json" in ctype:  # EDINET answers errors for a document as JSON
            raise EdinetError(self._scrub(f"document {doc_id} type={kind}: {resp.text[:300]}"))
        return resp.content


def edinet_key_from_env() -> str:
    return os.environ.get("EDINET_API_KEY", "").strip()


# ---------------------------------------------------------------- cache

def _path(cfg: Config, *parts: str) -> Path:
    p = Path(cfg.data_dir, "raw", "edinet", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def cached_document_lists(cfg: Config, asof: str, client: Edinet | None = None,
                          progress: bool = False) -> list[dict]:
    """All 有報 entries from daily lists in [asof - lookback, asof)."""
    end = dt.date.fromisoformat(asof)
    day = end - dt.timedelta(days=cfg.edinet_lookback_days)
    out: list[dict] = []
    fetched = 0
    while day < end:
        if day.weekday() < 5:
            ds = day.isoformat()
            path = _path(cfg, "list", f"{ds}.json")
            if path.exists():
                recs = json.loads(path.read_text(encoding="utf-8"))
            elif client is not None:
                recs = client.documents(ds)
                # recent lists can still change (withdrawals), so only
                # freeze them once they are a week old
                if day < dt.date.today() - dt.timedelta(days=7):
                    write_atomic(path, json.dumps(recs, ensure_ascii=False))
                fetched += 1
                time.sleep(cfg.edinet_pause_s)
                if progress and fetched % 20 == 0:
                    print(f"  EDINET lists: {ds}")
            else:
                recs = []
            out.extend(r for r in recs if r.get("docTypeCode") == YUHO)
        day += dt.timedelta(days=1)
    return out


def latest_yuho(records: list[dict], codes: list[str], asof: str, n: int = 1) -> pd.DataFrame:
    """Latest n 有報 per company, submitted before asof, not withdrawn.

    With n > 1 the result has one row per filing, newest first per company.
    """
    cols = ["code", "doc_id", "filer", "period_end", "submitted", "csv", "xbrl"]
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records)
    for c in ["secCode", "docID", "filerName", "periodEnd", "submitDateTime",
              "withdrawalStatus", "csvFlag", "xbrlFlag", "docTypeCode"]:
        if c not in df.columns:
            df[c] = None
    df = df[(df["docTypeCode"] == YUHO) & df["secCode"].notna() & df["docID"].notna()]
    df = df[df["withdrawalStatus"].fillna("0").astype(str) == "0"]
    df["submitted"] = pd.to_datetime(df["submitDateTime"], errors="coerce")
    df = df[df["submitted"] < pd.Timestamp(asof)]
    df["code"] = df["secCode"].astype(str).map(norm_code)
    df = df[df["code"].isin(set(codes))]
    df = df.sort_values(["code", "submitted"], ascending=[True, False]).groupby("code").head(n)
    return pd.DataFrame({
        "code": df["code"], "doc_id": df["docID"], "filer": df["filerName"],
        "period_end": df["periodEnd"], "submitted": df["submitted"],
        "csv": df["csvFlag"].astype(str) == "1", "xbrl": df["xbrlFlag"].astype(str) == "1",
    }).reset_index(drop=True)


def cached_document(cfg: Config, doc_id: str, kind: int, client: Edinet | None = None) -> bytes | None:
    path = _path(cfg, "docs", f"{doc_id}_type{kind}.zip")
    if path.exists():
        return path.read_bytes()
    if client is None:
        return None
    data = client.document(doc_id, kind)
    write_atomic(path, data)
    time.sleep(cfg.edinet_pause_s)
    return data
