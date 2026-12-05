"""Check the LLM's quotes against the filing, then combine runs.

A score only counts if its quote is really in the text. The check ignores
whitespace and full/half-width differences, then retries without
punctuation. Anything that still doesn't match is treated as made up: the
score drops to 0 and the moat or red flag is discarded.
"""

from __future__ import annotations

import statistics
from collections import Counter

from .config import Config
from .reader import CRITERIA
from .yuho import norm


class Source:
    def __init__(self, sections: dict[str, str]):
        joined = "\n".join(sections.values())
        self.exact = norm(joined)
        self.loose = norm(joined, strip_punct=True)

    def has(self, quote: str, min_chars: int) -> bool:
        q = norm(quote or "")
        if len(q) < min_chars:
            return False
        if q in self.exact:
            return True
        ql = norm(quote, strip_punct=True)
        return len(ql) >= min_chars and ql in self.loose


def verify(read: dict, source: Source, cfg: Config) -> dict:
    """Return a copy of one run with every unsupported claim removed."""
    out = {"scores": {}, "moats": [], "red_flags": [], "unverified": 0,
           "overseas_sales": None, "thesis": read.get("thesis", "")}
    for c in CRITERIA:
        s = dict(read.get("scores", {}).get(c, {"score": 0, "reason": "", "quote": ""}))
        s["verified"] = source.has(s.get("quote", ""), cfg.min_quote_chars)
        if s.get("score", 0) > 0 and not s["verified"]:
            out["unverified"] += 1
            s["claimed"] = s["score"]
            s["score"] = 0
        out["scores"][c] = s
    for m in read.get("moats", []):
        if source.has(m.get("quote", ""), cfg.min_quote_chars):
            out["moats"].append(m)
        else:
            out["unverified"] += 1
    for f in read.get("red_flags", []):
        if source.has(f.get("quote", ""), cfg.min_quote_chars):
            out["red_flags"].append(f)
        else:
            out["unverified"] += 1
    ov = read.get("overseas_sales") or {}
    if ov.get("stated") and source.has(ov.get("quote", ""), cfg.min_quote_chars):
        out["overseas_sales"] = float(ov.get("share_pct", 0))
    return out


def combine(runs: list[dict], cfg: Config) -> dict:
    """Average verified scores across runs and flag disagreement."""
    row: dict = {"runs": len(runs)}
    spreads = {}
    for c in CRITERIA:
        vals = [r["scores"][c]["score"] for r in runs]
        row[c] = round(statistics.mean(vals), 2) if vals else 0.0
        spreads[c] = (max(vals) - min(vals)) if vals else 0
    row["total"] = round(sum(row[c] for c in CRITERIA), 2)
    row["disagree"] = ", ".join(c for c, s in spreads.items() if s >= cfg.disagree_spread)
    row["unverified_claims"] = sum(r["unverified"] for r in runs)

    # dedupe per run in the model's own order (strongest first), not set order: set order follows
    # the hash seed, and ties in most_common() keep insertion order, so a set made moat_types and
    # the phase 3 bucket fallback (its first entry) change from process to process
    types = Counter()
    for r in runs:
        for t in dict.fromkeys(m["type"] for m in r["moats"]):
            types[t] += 1
    # a moat type counts if more than half the runs found evidence for it
    row["moat_types"] = ", ".join(t for t, n in types.most_common() if n * 2 > len(runs))
    flags = {}
    for r in runs:
        for f in r["red_flags"]:
            flags.setdefault(f["flag"], f["quote"])
    row["red_flags"] = " | ".join(list(flags)[:4])
    ov = [r["overseas_sales"] for r in runs if r["overseas_sales"] is not None]
    row["overseas_sales_pct"] = round(statistics.median(ov), 1) if ov else None
    row["thesis"] = runs[0]["thesis"] if runs else ""

    if row["disagree"]:
        verdict = "check_by_hand"
    elif (row["total"] >= cfg.strong_total and row["barriers_to_entry"] >= cfg.strong_min_barriers
          and row["pricing_power"] >= cfg.strong_min_pricing):
        verdict = "strong"
    elif row["total"] >= cfg.possible_total:
        verdict = "possible"
    else:
        verdict = "weak"
    row["verdict"] = verdict
    return row


def best_evidence(runs: list[dict], per_criterion: int = 1) -> dict[str, list[str]]:
    """Verified quotes to show in the report, by criterion, moats and flags."""
    ev: dict[str, list[str]] = {c: [] for c in CRITERIA}
    ev["moats"], ev["red_flags"] = [], []
    for r in runs:
        for c in CRITERIA:
            s = r["scores"][c]
            if s["score"] > 0 and s["verified"] and s["quote"] not in ev[c] and len(ev[c]) < per_criterion:
                ev[c].append(s["quote"])
        for m in r["moats"]:
            line = f"{m['type']}: {m['quote']}"
            if line not in ev["moats"] and len(ev["moats"]) < 3:
                ev["moats"].append(line)
        for f in r["red_flags"]:
            line = f"{f['flag']}: {f['quote']}"
            if line not in ev["red_flags"] and len(ev["red_flags"]) < 3:
                ev["red_flags"].append(line)
    return ev
