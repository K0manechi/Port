"""Phase 2 pipeline: Phase 1 shortlist -> 有報 -> LLM read -> verified scores."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from .config import Config
from .edinet import Edinet, cached_document, cached_document_lists, latest_yuho
from .evidence import Source, best_evidence, combine, verify
from .fundamentals import norm_code
from .reader import CRITERIA, PROMPT_VERSION, ReadError
from .yuho import SECTIONS, sections_from_csv_zip, sections_from_xbrl_zip, truncate


class LookaheadError(RuntimeError):
    pass


def check_asof(asof: str, cfg: Config, allow_past: bool, today: dt.date | None = None) -> None:
    today = today or dt.date.today()
    age = (today - dt.date.fromisoformat(asof)).days
    if age > cfg.max_asof_age_days and not allow_past:
        raise LookaheadError(
            f"asof {asof} is {age} days ago. The LLM already knows what happened to these "
            f"companies after that date, so its read would leak the future. Use a recent date, "
            f"or pass --allow-past if you only want to look, not to test.")


def read_previous(path: str | None) -> pd.DataFrame:
    """The last portfolio CSV as (code, name). No path: empty."""
    if not path:
        return pd.DataFrame(columns=["code", "name"])
    df = pd.read_csv(path, dtype={"code": str}, encoding="utf-8-sig")
    if "name" not in df.columns:
        df["name"] = ""
    df["code"] = df["code"].map(norm_code)
    return df[["code", "name"]].drop_duplicates("code").reset_index(drop=True)


def load_candidates(cfg: Config, asof: str, tag: str = "",
                    holdings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Phase 1 passes and near misses, plus every current holding whatever its
    Phase 1 status: a holding is only sold on a fresh read (see Phase 3)."""
    path = Path(cfg.out_dir, f"screen_{tag}{asof}.csv")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run `python -m moat screen --asof {asof}` first.")
    df = pd.read_csv(path, dtype={"code": str}, encoding="utf-8-sig")
    keep = df["status"].isin(cfg.phase2_statuses)
    parts = []
    if holdings is not None and len(holdings):
        keep |= df["code"].isin(set(holdings["code"]))
        # dropped before the screen (market, sector, liquidity): still read it
        parts.append(holdings[~holdings["code"].isin(df["code"])].assign(status="not_screened"))
    return pd.concat([df[keep], *parts], ignore_index=True)


def extract_sections(cfg: Config, filing: pd.Series, client: Edinet | None) -> dict[str, str]:
    """Text sections for one filing: cached, CSV first, XBRL if the CSV has too little."""
    cache = Path(cfg.data_dir, "derived", "sections", f"{filing['doc_id']}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    sections: dict[str, str] = {}
    if filing["csv"]:
        data = cached_document(cfg, filing["doc_id"], 5, client)
        if data:
            sections = sections_from_csv_zip(data)
    if len(sections) < 2 and filing["xbrl"]:
        data = cached_document(cfg, filing["doc_id"], 1, client)
        if data:
            sections = sections_from_xbrl_zip(data) or sections
    if sections:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(sections, ensure_ascii=False), encoding="utf-8")
    return sections


def _read_cached(reader, cfg: Config, doc_id: str, run: int, name: str, code: str,
                 sections: dict[str, str]) -> dict:
    model = getattr(reader, "model", "fake")
    path = Path(cfg.data_dir, "llm", f"{doc_id}_{model}_{PROMPT_VERSION}_run{run}.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = reader.read(name, code, sections)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def run_phase2(candidates: pd.DataFrame, filings: pd.DataFrame, sections: dict[str, dict],
               reader, cfg: Config, progress: bool = False):
    """Pure-ish core: everything is passed in, reads are cached under data/llm."""
    by_code = filings.set_index("code") if not filings.empty else pd.DataFrame()
    rows, evidence = [], {}
    for i, c in candidates.iterrows():
        code = c["code"]
        base = {"code": code, "name": c.get("name", ""), "phase1_status": c.get("status", ""),
                "quality_score": c.get("quality_score"), "failed_rules": c.get("failed_rules", "")}
        if code not in by_code.index:
            rows.append(base | {"verdict": "no_filing"})
            continue
        f = by_code.loc[code]
        meta = {"doc_id": f["doc_id"], "period_end": f["period_end"],
                "submitted": str(f["submitted"])[:10]}
        text = truncate(sections.get(code) or {}, cfg.max_chars_per_section)
        if not text:
            rows.append(base | meta | {"verdict": "no_text"})
            continue
        source = Source(text)
        runs = []
        try:
            for k in range(1, cfg.llm_runs + 1):
                raw = _read_cached(reader, cfg, f["doc_id"], k, str(base["name"]), code, text)
                runs.append(verify(raw, source, cfg))
        except ReadError as e:  # not cached, so the next run tries again
            rows.append(base | meta | {"verdict": "read_failed", "read_error": str(e)})
            if progress:
                print(f"  read {i + 1}/{len(candidates)} {code[:4]} {base['name']}: failed, {e}")
            continue
        row = base | meta | combine(runs, cfg)
        row["sections_found"] = ", ".join(k for k in SECTIONS if k in text)
        rows.append(row)
        evidence[code] = best_evidence(runs)
        if progress:
            print(f"  read {i + 1}/{len(candidates)} {code[:4]} {base['name']}: {row['verdict']}")

    df = pd.DataFrame(rows)
    for col in ["verdict", "total", *CRITERIA, "moat_types", "red_flags", "overseas_sales_pct",
                "disagree", "unverified_claims", "thesis", "doc_id", "period_end", "submitted",
                "sections_found", "read_error"]:
        if col not in df.columns:
            df[col] = None
    order = {"strong": 0, "check_by_hand": 1, "possible": 2, "weak": 3, "read_failed": 4, "no_text": 5,
             "no_filing": 6}
    df = df.assign(_o=df["verdict"].map(order)).sort_values(
        ["_o", "total", "quality_score"], ascending=[True, False, False]).drop(columns="_o")
    lead = ["code", "name", "verdict", "total", *CRITERIA, "moat_types", "red_flags",
            "overseas_sales_pct", "disagree", "unverified_claims", "thesis",
            "phase1_status", "quality_score", "failed_rules"]
    df = df[lead + [c for c in df.columns if c not in lead]].reset_index(drop=True)
    funnel = {"candidates": len(candidates), "with_filing": int((~df["verdict"].isin(["no_filing"])).sum()),
              "with_text": int((~df["verdict"].isin(["no_filing", "no_text"])).sum())}
    for v in ["strong", "check_by_hand", "possible", "weak", "read_failed"]:
        funnel[v] = int((df["verdict"] == v).sum())
    return df, evidence, funnel


# ---------------------------------------------------------------- output

def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v).replace("|", "/") for v in r) + " |")
    return "\n".join(lines) + "\n"


def write_phase2(df: pd.DataFrame, evidence: dict, funnel: dict, asof: str, cfg: Config,
                 tag: str = "") -> dict[str, Path]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"moat": out / f"moat_{tag}{asof}.csv", "report": out / f"moat_report_{tag}{asof}.md"}
    df.to_csv(paths["moat"], index=False, encoding="utf-8-sig")

    view = pd.DataFrame({
        "code": df["code"].str[:4], "name": df["name"], "verdict": df["verdict"],
        "total /8": df["total"], "barriers": df["barriers_to_entry"], "pricing": df["pricing_power"],
        "runway": df["runway"], "disruption": df["disruption_safety"],
        "moat types": df["moat_types"], "phase 1": df["phase1_status"],
    })
    md = [f"# Moat read, as of {asof}\n\n",
          "Phase 2: an LLM read each company's latest 有報. Every point below comes with a "
          "quote that was checked against the filing. Points whose quote wasn't in the text "
          "were set to 0.\n\n",
          "This step can't be backtested: the model knows how companies did after any past "
          "filing. Judge it going forward.\n\n",
          "## Funnel\n\n",
          _md_table(pd.DataFrame({"stage": list(funnel), "companies": list(funnel.values())})),
          "\n## Ranking\n\n",
          "Scores are 0 to 2 per criterion, averaged across runs. `check_by_hand` means the "
          "runs disagreed by 2 points on at least one criterion.\n\n",
          _md_table(view),
          "\n## Evidence\n\n"]
    show = df[df["verdict"].isin(["strong", "check_by_hand", "possible"])].head(25)
    for _, r in show.iterrows():
        ev = evidence.get(r["code"], {})
        md.append(f"### {r['code'][:4]} {r['name']} ({r['verdict']}, {r['total']}/8)\n\n")
        if r.get("thesis"):
            md.append(f"{r['thesis']}\n\n")
        for c in CRITERIA:
            quotes = ev.get(c) or []
            q = f" 「{quotes[0]}」" if quotes else ""
            md.append(f"- **{c}** {r[c]}{q}\n")
        for m in ev.get("moats", []):
            md.append(f"- moat, {m}\n")
        for fl in ev.get("red_flags", []):
            md.append(f"- red flag, {fl}\n")
        if r.get("disagree"):
            md.append(f"- runs disagreed on: {r['disagree']}\n")
        if r.get("unverified_claims"):
            md.append(f"- claims thrown out for quotes not in the filing: {int(r['unverified_claims'])}\n")
        md.append(f"- source: EDINET {r['doc_id']}, period ending {r['period_end']}, "
                  f"filed {r['submitted']}\n\n")
    missing = df[df["verdict"].isin(["no_filing", "no_text", "read_failed"])]
    if not missing.empty:
        md += ["## Not read\n\n",
               "`read_failed` reads aren't cached, so running `read` again retries them.\n\n",
               _md_table(missing[["code", "name", "verdict", "read_error"]])]
    paths["report"].write_text("".join(md), encoding="utf-8")
    return paths


def run_from_sources(cfg: Config, asof: str, candidates: pd.DataFrame, client, reader,
                     progress: bool = False):
    """EDINET index -> latest 有報 per candidate -> sections -> run_phase2."""
    if progress:
        print(f"EDINET daily lists, {cfg.edinet_lookback_days} days back from {asof} (cached) ...")
    records = cached_document_lists(cfg, asof, client, progress=progress)
    filings = latest_yuho(records, candidates["code"].tolist(), asof)
    if progress:
        print(f"  {len(filings)} of {len(candidates)} candidates have a 有報 in the window")
    sections = {}
    for _, f in filings.iterrows():
        sections[f["code"]] = extract_sections(cfg, f, client)
    return run_phase2(candidates, filings, sections, reader, cfg, progress=progress)
