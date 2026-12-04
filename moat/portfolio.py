"""Steps 6 to 8: pick names, weight them under the caps, round to lots,
check correlation, and compare with last year's portfolio."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import Config

EPS = 1e-9


# ---------------------------------------------------------------- Step 6: pick

def select(cands: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[str]]:
    """Greedy by score (plus the incumbent bonus), at most max_bucket_names per bucket.

    cands needs: code, score, bucket, incumbent (bool), forced_sell (str or "").
    """
    notes: list[str] = []
    c = cands[cands["forced_sell"].fillna("") == ""].copy()
    c["adj_score"] = c["score"] + np.where(c["incumbent"], cfg.incumbent_bonus, 0.0)
    c = c.sort_values(["adj_score", "score"], ascending=False)
    picked, per_bucket = [], {}
    for _, r in c.iterrows():
        if len(picked) >= min(cfg.target_names, cfg.max_names):
            break
        b = r["bucket"]
        if per_bucket.get(b, 0) >= cfg.max_bucket_names:
            notes.append(f"{r['code'][:4]} {r['name']} skipped: bucket '{b}' already has "
                         f"{cfg.max_bucket_names} names")
            continue
        per_bucket[b] = per_bucket.get(b, 0) + 1
        picked.append(r["code"])
    return c[c["code"].isin(picked)].reset_index(drop=True), notes


# ---------------------------------------------------------------- Step 6: weights

def _give(w: pd.Series, amount: float, ok: pd.Series) -> tuple[pd.Series, float]:
    """Spread `amount` over names where ok is True, pro rata to weight. Returns leftover."""
    room = w[ok]
    if amount <= EPS or room.sum() <= EPS:
        return w, amount
    w = w.copy()
    w[ok] += amount * room / room.sum()
    return w, 0.0


def apply_caps(w: pd.Series, bucket: pd.Series, overseas: pd.Series, cfg: Config):
    """Trim equal (or any) weights to the caps. What can't be placed stays as cash.

    Returns (weights, cash, caps that bound).
    """
    w = w.astype(float).copy()
    bound: set[str] = set()
    cash = 0.0
    for _ in range(200):
        changed = False
        ovs_avg = float((w * overseas).sum() / w.sum()) if w.sum() > EPS else 0.0
        ovs_tight = ovs_avg >= cfg.max_overseas - 1e-6

        def ok_recipient(exclude_bucket=None):
            bw = w.groupby(bucket).transform("sum")
            ok = (w < cfg.max_weight - EPS) & (bw < cfg.max_bucket_weight - EPS)
            if exclude_bucket is not None:
                ok &= bucket != exclude_bucket
            if ovs_tight:
                ok &= overseas <= cfg.max_overseas
            return ok

        over = w > cfg.max_weight + EPS
        if over.any():
            excess = float((w[over] - cfg.max_weight).sum())
            w[over] = cfg.max_weight
            w, left = _give(w, excess, ok_recipient())
            cash += left
            bound.add("position")
            changed = True

        bw = w.groupby(bucket).sum()
        for b, total in bw.items():
            if total > cfg.max_bucket_weight + EPS:
                names = bucket == b
                excess = total - cfg.max_bucket_weight
                w[names] *= cfg.max_bucket_weight / total
                w, left = _give(w, excess, ok_recipient(exclude_bucket=b))
                cash += left
                bound.add("bucket")
                changed = True

        invested = w.sum()
        if invested > EPS:
            avg = float((w * overseas).sum() / invested)
            if avg > cfg.max_overseas + 1e-6:
                hi = overseas > cfg.max_overseas
                lo = ~hi
                if not lo.any() or w[lo].sum() <= EPS:
                    bound.add("overseas (can't be met with these names)")
                    break
                wh, wl = w[hi].sum(), w[lo].sum()
                sh, sl = float((w[hi] * overseas[hi]).sum()), float((w[lo] * overseas[lo]).sum())
                # move a share x of the high-overseas weight to the low ones, pro rata
                denom = sh / invested - (wh / wl) * sl / invested
                x = min(1.0, (avg - cfg.max_overseas) / denom) if denom > EPS else 1.0
                w[lo] *= 1 + x * wh / wl
                w[hi] *= 1 - x
                bound.add("overseas")
                changed = True
        if not changed:
            break
    return w, cash, bound


def weights(selected: pd.DataFrame, cfg: Config):
    n = len(selected)
    if n == 0:
        return pd.Series(dtype=float), 1.0, set()
    w = pd.Series(1.0 / n, index=selected["code"].values)
    bucket = pd.Series(selected["bucket"].values, index=w.index)
    ovs = pd.Series(selected["overseas_share"].values, index=w.index).astype(float)
    w, cash, bound = apply_caps(w, bucket, ovs, cfg)
    cash = max(0.0, 1.0 - w.sum())
    return w, cash, bound


def to_lots(w: pd.Series, price: pd.Series, cfg: Config) -> pd.DataFrame:
    rows = []
    for code, wt in w.items():
        p = float(price.get(code, np.nan))
        target = wt * cfg.capital
        if not p > 0:
            rows.append({"code": code, "target_yen": target, "shares": 0, "cost": 0.0, "lot_too_big": True})
            continue
        lots = math.floor(target / (p * cfg.lot_size))
        shares = lots * cfg.lot_size
        rows.append({"code": code, "target_yen": round(target), "shares": shares,
                     "cost": shares * p, "lot_too_big": p * cfg.lot_size > target})
    df = pd.DataFrame(rows)
    df["final_weight"] = df["cost"] / cfg.capital
    return df


# ---------------------------------------------------------------- Step 7: correlation

def weekly_returns(prices: pd.DataFrame, asof: str, weeks: int) -> pd.DataFrame:
    """prices: date, code, close (adjusted). Only data on or before asof."""
    p = prices[prices["date"] <= pd.Timestamp(asof)]
    wide = p.pivot_table(index="date", columns="code", values="close").sort_index()
    weekly = wide.resample("W-FRI").last()
    return weekly.pct_change(fill_method=None).iloc[1:].tail(weeks)


def correlation_report(rets: pd.DataFrame, names: list[str], cfg: Config) -> pd.DataFrame:
    cols = ["a", "b", "corr_all", "corr_worst_weeks", "weeks", "worst_weeks", "flag"]
    names = [n for n in names if n in rets.columns]
    if len(names) < 2:
        return pd.DataFrame(columns=cols)
    mkt = rets[cfg.market_proxy] if cfg.market_proxy in rets.columns else rets[names].mean(axis=1)
    cut = mkt.quantile(cfg.worst_share)
    worst = mkt <= cut
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = rets[[a, b]].dropna()
            pw = pair[worst.reindex(pair.index, fill_value=False)]
            c_all = pair[a].corr(pair[b]) if len(pair) > 10 else np.nan
            c_w = pw[a].corr(pw[b]) if len(pw) > 3 else np.nan
            flag = any(x > cfg.corr_flag for x in (c_all, c_w) if not pd.isna(x))
            rows.append({"a": a, "b": b, "corr_all": round(c_all, 2) if not pd.isna(c_all) else np.nan,
                         "corr_worst_weeks": round(c_w, 2) if not pd.isna(c_w) else np.nan,
                         "weeks": len(pair), "worst_weeks": len(pw), "flag": flag})
    return pd.DataFrame(rows, columns=cols).sort_values("corr_all", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- Step 8: changes

def changes(prev: set[str], selected: list[str], table: pd.DataFrame) -> pd.DataFrame:
    """What changed since the last portfolio, and why."""
    t = table.set_index("code")
    rows = []
    for code in sorted(set(selected) - prev):
        r = t.loc[code]
        rows.append({"code": code, "name": r["name"], "change": "added",
                     "why": f"score {r['score']:.1f}" + ("" if prev else " (first portfolio)")})
    for code in sorted(prev - set(selected)):
        if code in t.index:
            r = t.loc[code]
            if r.get("forced_sell"):
                why = f"sold: {r['forced_sell']}"
            elif r.get("stage") != "scored":
                why = f"dropped out at: {r['stage']}"
            else:
                why = f"outscored by higher-scoring names, even with the holder bonus (score {r['score']:.1f})"
            rows.append({"code": code, "name": r["name"], "change": "removed", "why": why})
        else:
            rows.append({"code": code, "name": "", "change": "removed",
                         "why": "no longer a Phase 2 candidate"})
    return pd.DataFrame(rows, columns=["code", "name", "change", "why"])
