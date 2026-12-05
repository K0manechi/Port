"""Phase 3: price check and portfolio.

Hohn decides which businesses qualify (Phases 1 and 2, plus Step 1 here).
Buffett decides whether the price is right (Steps 2 and 3). TCI's Japan
angle adds a small governance bonus (Step 4). Steps 5 to 8 score, build the
portfolio, check correlation and compare with last year.

Every threshold lives in config.py and is printed in the report.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .edinet import cached_document, cached_document_lists, latest_yuho
from .facts import facts_from_csv_zip, facts_from_xbrl_zip, filing_years, governance, merge_filings
from .portfolio import changes, correlation_report, select, to_lots, weekly_returns, weights
from .valuation import implied_growth

STAGES = [
    "holding not read in Phase 2",  # in --previous but not in moat_<date>.csv
    "Phase 2 verdict",          # not strong / possible
    "waiting for your review",  # check_by_hand, not yet marked in reviewed_verdicts.csv
    "Phase 1 near miss",        # failed a rule other than the equity ratio
    "Phase 1 fail",             # a holding read in Phase 2 although Phase 1 failed it
    "no 有報 data",
    "Step 1: operating ROIC",
    "Step 2: earnings quality",
    "Step 3: price",
    "scored",
]

# What company_numbers() fills in. A company without 有報 data gets none of
# them, so the table gets every column up front (all NaN if nobody has data).
NUMBER_COLS = [
    "detail_years", "detail_first_fy", "detail_last_fy", "op_roic_median", "op_roic_min",
    "roic_below_bar_2y", "fcf_ni_median", "capex_da_median", "net_debt", "nd_ebitda", "market_cap", "ev",
    "fcf0", "implied_growth", "achieved_growth", "growth_gap", "fcf_ev", "fcf_ev_spread", "cross_holdings",
    "cross_holdings_source", "netcash_xh_mcap", "pbr", "payout_5y", "has_parent", "outside_director_share",
]


# ---------------------------------------------------------------- inputs

def read_pairs(path: str | None, col: str) -> dict[str, str]:
    """A two-column CSV (code,<col>) as a dict. Missing file: empty."""
    if not path or not Path(path).exists():
        return {}
    df = pd.read_csv(path, dtype=str, comment="#").fillna("")
    out = {}
    for _, r in df.iterrows():
        code = str(r["code"]).strip()
        code = code + "0" if len(code) == 4 else code
        out[code] = str(r[col]).strip()
    return out


def load_phase_outputs(cfg: Config, asof: str, tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    screen = Path(cfg.out_dir, f"screen_{tag}{asof}.csv")
    moat = Path(cfg.out_dir, f"moat_{tag}{asof}.csv")
    for p, cmd in ((screen, "screen"), (moat, "read")):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing. Run `python -m moat {cmd} --asof {asof}` first.")
    s = pd.read_csv(screen, dtype={"code": str}, encoding="utf-8-sig")
    m = pd.read_csv(moat, dtype={"code": str}, encoding="utf-8-sig")
    return s, m


def filing_facts(cfg: Config, filing: pd.Series, client) -> list[dict]:
    """All facts of one filing, cached. CSV first, inline XBRL if the CSV is missing or empty."""
    cache = Path(cfg.data_dir, "derived", "facts", f"{filing['doc_id']}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    facts: list[dict] = []
    if filing["csv"]:
        data = cached_document(cfg, filing["doc_id"], 5, client)
        if data:
            facts = facts_from_csv_zip(data)
    if not any(f["context"] == "CurrentYearDuration" for f in facts) and filing["xbrl"]:
        data = cached_document(cfg, filing["doc_id"], 1, client)
        if data:
            facts = facts_from_xbrl_zip(data)
    if facts:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
    return facts


def load_details(cfg: Config, asof: str, codes: list[str], client, progress: bool = False) -> dict:
    """code -> {"years": DataFrame by fiscal year, "gov": dict, "filings": int}."""
    long_cfg = dataclasses.replace(cfg, edinet_lookback_days=cfg.phase3_lookback_days)
    if progress:
        print(f"EDINET daily lists, {cfg.phase3_lookback_days} days back (cached) ...")
    records = cached_document_lists(long_cfg, asof, client, progress=progress)
    filings = latest_yuho(records, codes, asof, n=cfg.phase3_filings)
    out = {}
    for code, g in filings.groupby("code"):
        per, gov = [], None
        for _, f in g.iterrows():  # newest first
            facts = filing_facts(cfg, f, client)
            if not facts:
                continue
            if gov is None:
                gov = governance(facts)
            per.append((str(f["submitted"]), filing_years(facts, str(f["period_end"]))))
        out[code] = {"years": merge_filings(per), "gov": gov or {}, "filings": len(per)}
    return out


# ---------------------------------------------------------------- per company

def _ym(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m")


def _median(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(xs)) if xs else float("nan")


def _f(x) -> float:
    return float("nan") if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def company_numbers(annual: pd.DataFrame, detail: dict | None, srow: pd.Series, cfg: Config) -> dict:
    """Steps 1 to 4 for one company. annual: its J-Quants annual reports (point in time)."""
    out: dict = {"detail_years": 0}
    if not detail or detail["years"].empty:
        return out
    jq = {_ym(r["fy_end"]): r for _, r in annual.iterrows()}
    yrs = detail["years"].copy()
    yrs["ym"] = yrs["fy_end"].map(_ym)
    yrs = yrs[yrs["ym"].isin(jq)].sort_values("fy_end").tail(5)
    rows = []
    for _, d in yrs.iterrows():
        j = jq[d["ym"]]
        sales, op, sheq, cash = _f(j["Sales"]), _f(j["OP"]), _f(j["ShEq"]), _f(j["CashEq"])
        if math.isnan(sheq):  # 株主資本 blank: 純資産 is the next best capital figure
            sheq = _f(j.get("Eq"))
        ni = _f(j["NP"]) if not math.isnan(_f(j["NP"])) else _f(d.get("net_income"))
        cfo = _f(d.get("cfo")) if not math.isnan(_f(d.get("cfo"))) else _f(j["CFO"])
        capex_parts = [_f(d.get("capex_ppe")), _f(d.get("capex_intangible"))]
        capex = sum(x for x in capex_parts if not math.isnan(x)) if any(not math.isnan(x) for x in capex_parts) else float("nan")
        da = _f(d.get("da"))
        # no borrowing lines in a filing that has a cash flow statement = no debt
        debt = _f(d.get("debt"))
        if math.isnan(debt) and not math.isnan(_f(d.get("cfo"))):
            debt = 0.0
        inv = _f(d.get("investment_securities"))
        if math.isnan(inv):
            inv = _f(d.get("cross_holdings"))
        inv = 0.0 if math.isnan(inv) else inv
        excess = max(0.0, (0.0 if math.isnan(cash) else cash) - sales * cfg.operating_cash_months / 12)
        ic = sheq + debt - excess - inv
        nopat = op * (1 - cfg.tax_rate)
        if math.isnan(ic) or math.isnan(nopat):  # equity, debt or profit unknown
            roic = float("nan")
        elif ic > 0:
            roic = nopat / ic
        else:  # runs on no operating capital at all
            roic = 1.0 if op > 0 else float("nan")
        fcf = cfo - capex
        rows.append(dict(fy=d["fy_end"], sales=sales, op=op, ni=ni, sheq=sheq, cash=cash, debt=debt,
                         da=da, capex=capex, fcf=fcf, roic=roic, xh=_f(d.get("cross_holdings")), inv=inv,
                         div=_f(d.get("dividends_paid")), bb=_f(d.get("buybacks"))))
    if not rows:
        return out
    y = pd.DataFrame(rows)
    last = y.iloc[-1]
    out["detail_years"] = len(y)
    out["detail_first_fy"], out["detail_last_fy"] = str(y["fy"].iloc[0])[:10], str(y["fy"].iloc[-1])[:10]

    # Step 1
    out["op_roic_median"] = _median(y["roic"])
    out["op_roic_min"] = float(y["roic"].min())
    tail = y["roic"].tail(2)
    out["roic_below_bar_2y"] = bool(len(tail) == 2 and (tail < cfg.op_roic_median_min).all())

    # Step 2
    out["fcf_ni_median"] = _median([f / n if n > 0 else None for f, n in zip(y["fcf"], y["ni"])])
    out["capex_da_median"] = _median([c / d if d > 0 else None for c, d in zip(y["capex"], y["da"])])
    ebitda = last["op"] + (0.0 if math.isnan(last["da"]) else last["da"])
    net_debt = last["debt"] - last["cash"]
    out["net_debt"] = net_debt
    out["nd_ebitda"] = net_debt / ebitda if ebitda > 0 else float("nan")

    # Step 3
    mcap = _f(srow.get("market_cap"))
    fcf0 = float(y["fcf"].tail(cfg.fcf_avg_years).mean())
    ev = mcap + last["debt"] - last["cash"]
    out.update(market_cap=mcap, ev=ev, fcf0=fcf0)
    out["implied_growth"] = implied_growth(ev, fcf0, cfg.discount_rate, cfg.terminal_growth, cfg.dcf_years)
    out["achieved_growth"] = _f(srow.get(cfg.growth_record))
    out["growth_gap"] = out["achieved_growth"] - out["implied_growth"]
    out["fcf_ev"] = fcf0 / ev if ev > 0 else float("nan")
    out["fcf_ev_spread"] = out["fcf_ev"] - cfg.jgb10y

    # Step 4
    xh = last["xh"] if not math.isnan(last["xh"]) else last["inv"]
    out["cross_holdings"] = xh
    out["cross_holdings_source"] = "株式の保有状況" if not math.isnan(last["xh"]) else "投資有価証券 (fallback)"
    out["netcash_xh_mcap"] = (last["cash"] - last["debt"] + xh) / mcap if mcap > 0 else float("nan")
    out["pbr"] = mcap / last["sheq"] if last["sheq"] > 0 else float("nan")
    ni_sum = y["ni"].sum()
    paid = (y["div"].fillna(0) + y["bb"].fillna(0)).sum()
    out["payout_5y"] = paid / ni_sum if ni_sum > 0 else float("nan")
    gov = detail.get("gov") or {}
    out["has_parent"] = gov.get("has_parent")
    od, off = gov.get("outside_directors"), gov.get("officers")
    out["outside_director_share"] = od / off if od is not None and off else float("nan")
    return out


# ---------------------------------------------------------------- gates and score

def _pct(s: pd.Series, higher: bool = True) -> pd.Series:
    return s.astype(float).rank(pct=True, ascending=higher)


def _mean_cols(df: pd.DataFrame) -> pd.Series:
    return df.mean(axis=1, skipna=True)


def score(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Step 5: percentile ranks among the companies passed in, then weights."""
    d = df.copy()
    d["part_moat"] = _mean_cols(pd.DataFrame({
        "p1": _pct(d["quality_score"]), "p2": _pct(d["total"])}))
    d["part_quality"] = _mean_cols(pd.DataFrame({
        "fcf": _pct(d["fcf_ni_median"]), "capex": _pct(d["capex_da_median"], False),
        "debt": _pct(d["nd_ebitda"], False)}))
    d["part_value"] = _mean_cols(pd.DataFrame({
        "gap": _pct(d["growth_gap"]), "yield": _pct(d["fcf_ev_spread"])}))
    pbr_flag = ((d["pbr"] < 1) & (d["op_roic_median"] >= cfg.op_roic_median_min)).astype(float)
    parent = d["has_parent"].map(lambda v: np.nan if v is None or (isinstance(v, float) and math.isnan(v))
                                 else float(bool(v)))
    d["part_governance"] = _mean_cols(pd.DataFrame({
        "cash": _pct(d["netcash_xh_mcap"]), "pbr": _pct(pbr_flag), "payout": _pct(d["payout_5y"], False),
        "parent": _pct(parent), "board": _pct(d["outside_director_share"], False)}))
    d["pbr_under_1_with_moat"] = pbr_flag.astype(bool)
    d["score"] = 100 * (cfg.w_moat * d["part_moat"].fillna(0) + cfg.w_quality * d["part_quality"].fillna(0)
                        + cfg.w_value * d["part_value"].fillna(0)
                        + cfg.w_governance * d["part_governance"].fillna(0))
    for c in ["part_moat", "part_quality", "part_value", "part_governance", "score"]:
        d[c] = d[c].round(3 if c != "score" else 1)
    return d


def run_phase3(screen: pd.DataFrame, moat: pd.DataFrame, annual: pd.DataFrame, details: dict,
               cfg: Config, reviewed: dict | None = None, buckets: dict | None = None,
               previous: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Gates (Steps 0 to 3), numbers (Step 4) and score (Step 5) for every Phase 2 company."""
    reviewed, buckets, previous = reviewed or {}, buckets or {}, previous or set()
    s = screen.set_index("code")
    groups = dict(tuple(annual.groupby("Code"))) if not annual.empty else {}
    rows = []
    for _, m in moat.iterrows():
        code = m["code"]
        srow = s.loc[code] if code in s.index else pd.Series(dtype=object)
        verdict = reviewed.get(code) or m["verdict"]
        held = code in previous
        r = {"code": code, "name": m["name"], "verdict": verdict, "total": m.get("total"),
             "moat_types": m.get("moat_types"), "phase1_status": srow.get("status"),
             "failed_rules": srow.get("failed_rules"), "quality_score": srow.get("quality_score"),
             "last_close": srow.get("last_close"), "incumbent": held}
        nums = company_numbers(groups.get(code, pd.DataFrame()), details.get(code), srow, cfg)
        r.update(nums)

        # bucket and overseas share (Step 6 inputs)
        first_type = str(m.get("moat_types") or "").split(",")[0].strip()
        r["bucket"] = buckets.get(code) or first_type or "unknown"
        r["bucket_source"] = "buckets.csv" if code in buckets else "Phase 2 first guess"
        ovs = m.get("overseas_sales_pct")
        known = ovs is not None and not (isinstance(ovs, float) and math.isnan(ovs))
        r["overseas_share"] = float(ovs) / 100 if known else cfg.overseas_unknown
        r["overseas_source"] = "有報 (quote checked)" if known else f"unknown, assumed {cfg.overseas_unknown:.0%}"

        # the gates, in order; the first one failed is the stage
        why = []
        if verdict == "check_by_hand":
            stage = "waiting for your review"
        elif verdict not in cfg.phase3_verdicts:
            stage = "Phase 2 verdict"
            why.append(f"verdict {verdict}")
        elif r["phase1_status"] == "near_miss" and str(r["failed_rules"]).strip() != "clean_balance_sheet":
            stage = "Phase 1 near miss"
            why.append(f"failed {r['failed_rules']}")
        elif r["phase1_status"] not in ("pass", "near_miss"):
            stage = "Phase 1 fail"
            why.append(f"Phase 1 status {r['phase1_status'] or 'not screened'}")
        elif nums.get("detail_years", 0) < cfg.min_detail_years:
            stage = "no 有報 data"
            why.append(f"{nums.get('detail_years', 0)} years found")
        else:
            stage = None
            if not (nums["op_roic_median"] >= cfg.op_roic_median_min and nums["op_roic_min"] >= cfg.op_roic_floor):
                stage = "Step 1: operating ROIC"
                why.append("operating ROIC unknown (equity, debt or profit missing)"
                           if math.isnan(nums["op_roic_median"]) else
                           f"median {nums['op_roic_median']:.1%}, worst {nums['op_roic_min']:.1%}")
            q = []
            if not nums["fcf_ni_median"] >= cfg.min_fcf_ni:
                q.append(f"FCF/NI {nums['fcf_ni_median']:.2f}")
            if not nums["capex_da_median"] <= cfg.max_capex_da:
                q.append(f"capex/D&A {nums['capex_da_median']:.2f}")
            if not (nums["net_debt"] <= 0 or nums["nd_ebitda"] < cfg.max_nd_ebitda):
                q.append(f"net debt/EBITDA {nums['nd_ebitda']:.2f}")
            if q and stage is None:
                stage = "Step 2: earnings quality"
            why += q
            ig, ag = nums["implied_growth"], nums["achieved_growth"]
            if not (ig <= ag):
                if stage is None:
                    stage = "Step 3: price"
                why.append("FCF not positive" if math.isnan(ig) else f"price implies {ig:.1%} growth vs {ag:.1%} achieved")
            stage = stage or "scored"
        r["stage"] = stage
        r["why"] = "; ".join(why)

        # Step 8: sell triggers for current holdings
        sell = []
        if held:
            if verdict == "weak":
                sell.append("Phase 2 verdict fell to weak")
            if nums.get("roic_below_bar_2y"):
                sell.append(f"operating ROIC below {cfg.op_roic_median_min:.0%} two years running")
            ig, ag = nums.get("implied_growth", np.nan), nums.get("achieved_growth", np.nan)
            if ig > cfg.extreme_price_multiple * max(ag, 0.01):
                sell.append(f"price implies {ig:.1%} growth, over {cfg.extreme_price_multiple:g}x the record")
        r["forced_sell"] = "; ".join(sell)
        rows.append(r)

    # A holding Phase 2 didn't read can't be checked against the sell triggers.
    # Don't let it vanish quietly: list it, and say how to fix it.
    for code in sorted(previous - set(moat["code"])):
        rows.append({"code": code, "name": s.loc[code, "name"] if code in s.index else "",
                     "verdict": "not read", "incumbent": True, "detail_years": 0, "forced_sell": "",
                     "bucket": buckets.get(code, "unknown"), "overseas_share": cfg.overseas_unknown,
                     "stage": "holding not read in Phase 2",
                     "why": "run `python -m moat read --previous <last portfolio CSV>` for this date"})

    if not rows:
        raise RuntimeError("Phase 2 has no companies for this date, so there is nothing to score. "
                           "Check the moat_<date>.csv and screen reports.")
    t = pd.DataFrame(rows)
    for c in NUMBER_COLS:
        if c not in t.columns:
            t[c] = np.nan
    # holdings stay eligible unless a sell trigger fired: failing a gate is not a reason to sell
    eligible = (t["stage"] == "scored") | (t["incumbent"] & (t["forced_sell"] == "")
                                            & (t["detail_years"] >= cfg.min_detail_years))
    t["eligible"] = eligible
    scored = score(t[eligible], cfg) if eligible.any() else t.iloc[0:0]
    for c in ["part_moat", "part_quality", "part_value", "part_governance", "score", "pbr_under_1_with_moat"]:
        t[c] = scored[c] if c in scored else np.nan
    funnel = {"Phase 2 companies": len(t)}
    for st in STAGES:
        funnel[st] = int((t["stage"] == st).sum())
    funnel["eligible (scored + holdings kept)"] = int(eligible.sum())
    order = {st: i for i, st in enumerate(reversed(STAGES))}
    t = t.assign(_o=t["stage"].map(order)).sort_values(["_o", "score"], ascending=[True, False]).drop(columns="_o")
    return t.reset_index(drop=True), funnel


def build_portfolio(table: pd.DataFrame, cfg: Config, price_loader, asof: str,
                    previous: set[str] | None = None) -> dict:
    """Steps 6 to 8 on the scored table.

    price_loader(codes) -> DataFrame(date, code, close) or None. It is called
    only for the names picked, plus the market proxy.
    """
    previous = previous or set()
    cands = table[table["eligible"]].copy()
    picked, notes = select(cands, cfg)
    w, cash, bound = weights(picked, cfg)
    port = picked.copy()
    port["target_weight"] = port["code"].map(w).round(4)
    price = pd.Series(port["last_close"].values, index=port["code"]).astype(float)
    lots = to_lots(w, price, cfg) if len(w) else pd.DataFrame(columns=["code", "shares", "cost", "final_weight", "lot_too_big", "target_yen"])
    port = port.merge(lots, on="code", how="left")
    invested = float(port["cost"].sum()) if len(port) else 0.0
    ovs = float((port["target_weight"] * port["overseas_share"]).sum() / port["target_weight"].sum()) if len(port) else np.nan

    corr = pd.DataFrame()
    prices = price_loader(port["code"].tolist() + [cfg.market_proxy]) if price_loader and len(port) >= 2 else None
    if prices is not None and not prices.empty:
        rets = weekly_returns(prices, asof, cfg.corr_weeks)
        corr = correlation_report(rets, port["code"].tolist(), cfg)
    return {"portfolio": port, "cash_weight": cash, "cash_yen": cfg.capital - invested,
            "bound": bound, "notes": notes, "overseas_avg": ovs, "correlation": corr,
            "changes": changes(previous, port["code"].tolist(), table)}


# ---------------------------------------------------------------- output

def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) or v is None
                                        else str(v).replace("|", "/") for v in r) + " |")
    return "\n".join(lines) + "\n"


def _p(x, d=1):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{d}f}%"


def _n(x, d=2):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


PORTFOLIO_COLS = ["code", "name", "bucket", "bucket_source", "target_weight", "final_weight", "shares",
                  "last_close", "cost", "lot_too_big", "score", "part_moat", "part_quality", "part_value",
                  "part_governance", "verdict", "total", "quality_score", "op_roic_median", "fcf_ni_median",
                  "capex_da_median", "nd_ebitda", "implied_growth", "achieved_growth", "growth_gap",
                  "fcf_ev", "netcash_xh_mcap", "pbr", "payout_5y", "has_parent", "outside_director_share",
                  "overseas_share", "overseas_source", "incumbent"]


def write_phase3(table: pd.DataFrame, funnel: dict, result: dict, asof: str, cfg: Config,
                 known: list[str] | None = None, screen: pd.DataFrame | None = None,
                 tag: str = "") -> dict[str, Path]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"portfolio": out / f"portfolio_{tag}{asof}.csv",
             "candidates": out / f"portfolio_candidates_{tag}{asof}.csv",
             "report": out / f"portfolio_report_{tag}{asof}.md"}
    port = result["portfolio"]
    port[[c for c in PORTFOLIO_COLS if c in port.columns]].to_csv(paths["portfolio"], index=False, encoding="utf-8-sig")
    table.to_csv(paths["candidates"], index=False, encoding="utf-8-sig")

    md = [f"# Portfolio, as of {asof}\n\n",
          "Phase 3: Hohn picks the businesses, Buffett checks the price. Nothing here trades on its "
          "own. Read the top names and approve the list yourself.\n\n",
          "## Funnel\n\n", _md(pd.DataFrame({"stage": list(funnel), "companies": list(funnel.values())})),
          "\n## Portfolio\n\n"]
    view = pd.DataFrame({
        "code": port["code"].str[:4], "name": port["name"], "bucket": port["bucket"],
        "weight": port["target_weight"].map(lambda x: _p(x)), "shares": port["shares"],
        "cost (yen)": port["cost"].map(lambda x: f"{x:,.0f}"), "score": port["score"],
        "implied g": port["implied_growth"].map(_p), "record g": port["achieved_growth"].map(_p),
        "op ROIC": port["op_roic_median"].map(_p), "overseas": port["overseas_share"].map(lambda x: _p(x, 0)),
        "held": port["incumbent"].map(lambda x: "yes" if x else ""),
    }) if len(port) else pd.DataFrame()
    md.append(_md(view))
    md.append(f"\nCash: {result['cash_weight']:.1%} of the target weights could not be placed under the caps. "
              f"After rounding to {cfg.lot_size}-share lots, {result['cash_yen']:,.0f} yen of "
              f"{cfg.capital:,.0f} is left over.\n\n")
    md.append(f"Weighted overseas sales share: {_p(result['overseas_avg'], 0)} (cap {cfg.max_overseas:.0%}).\n\n")
    if result["bound"]:
        md.append("Caps that bound: " + ", ".join(sorted(result["bound"])) + ".\n\n")
    too_big = port[port["lot_too_big"] == True] if len(port) else port  # noqa: E712
    for _, r in too_big.iterrows():
        md.append(f"- {r['code'][:4]} {r['name']}: one {cfg.lot_size}-share lot costs more than its target "
                  f"weight. Buy 単元未満株, raise the capital, or skip it.\n")
    for n in result["notes"]:
        md.append(f"- {n}\n")
    unk = port[port["overseas_source"].str.startswith("unknown")] if len(port) else port
    if len(unk):
        md.append(f"- overseas share unknown, {cfg.overseas_unknown:.0%} assumed for: "
                  + ", ".join(unk["code"].str[:4]) + "\n")

    ch = result["changes"].assign(code=result["changes"]["code"].str[:4])
    md += ["\n## Changes since the last portfolio\n\n", _md(ch)]

    md.append("\n## Correlation (warning light only)\n\n")
    corr = result["correlation"]
    if corr is None or corr.empty:
        md.append("_not run: no price history for these names_\n")
    else:
        md.append(f"Weekly returns over up to {cfg.corr_weeks} weeks. \"Worst weeks\" are the market's worst "
                  f"{cfg.worst_share:.0%}. A flag means: reread both names and check their buckets. It never "
                  "adds or drops a stock.\n\n")
        names = dict(zip(table["code"], table["name"]))
        cv = corr.assign(a=corr["a"].map(lambda c: f"{c[:4]} {names.get(c, '')}"),
                         b=corr["b"].map(lambda c: f"{c[:4]} {names.get(c, '')}"),
                         flag=corr["flag"].map(lambda f: "FLAG" if f else ""))
        md.append(_md(cv))

    md.append("\n## Ranking (everyone who reached Step 5)\n\n")
    elig = table[table["eligible"]].sort_values("score", ascending=False)
    md.append(_md(pd.DataFrame({
        "code": elig["code"].str[:4], "name": elig["name"], "score": elig["score"],
        "moat": elig["part_moat"], "quality": elig["part_quality"], "value": elig["part_value"],
        "governance": elig["part_governance"], "bucket": elig["bucket"],
        "PBR<1 + moat": elig["pbr_under_1_with_moat"].map(lambda x: "yes" if x is True else ""),
        "net cash + 政策保有 / mcap": elig["netcash_xh_mcap"].map(_p),
    })))

    md.append("\n## Dropped before scoring\n\n")
    dropped = table[~table["eligible"]]
    md.append(_md(pd.DataFrame({"code": dropped["code"].str[:4], "name": dropped["name"],
                                "stage": dropped["stage"], "why": dropped["why"]})))

    if known:
        md.append("\n## Your known-moat list\n\n")
        t = table.set_index("code")
        s = screen.set_index("code") if screen is not None else pd.DataFrame()
        rows = []
        for code in known:
            if code in t.index:
                r = t.loc[code]
                where = "in the portfolio" if code in set(port["code"]) else (
                    "reached Step 5" if r["eligible"] else f"stopped at {r['stage']}")
            elif code in s.index:
                where = f"stopped in Phase 1 ({s.loc[code, 'status']})" if s.loc[code, "status"] not in cfg.phase2_statuses \
                    else "stopped in Phase 2 (not read or no filing)"
            else:
                where = "not screened (market, sector, code list or liquidity)"
            rows.append({"code": code[:4], "name": t.loc[code, "name"] if code in t.index else "", "where": where})
        reached = sum(1 for r in rows if r["where"] in ("in the portfolio", "reached Step 5"))
        md.append(f"{reached} of {len(rows)} reached Step 5.\n\n")
        md.append(_md(pd.DataFrame(rows)))

    md.append("\n## Weights and thresholds used\n\n```\n")
    fields = list(dataclasses.asdict(cfg))
    start = fields.index("phase3_verdicts")
    for k in fields[start:] + ["operating_cash_months", "tax_rate"]:
        md.append(f"{k} = {getattr(cfg, k)}\n")
    md.append("```\n\nJGB 10-year yield is shown in FCF/EV spread only. It is the same for every "
              "company, so it never changes a rank.\n")
    paths["report"].write_text("".join(md), encoding="utf-8")
    return paths
