"""Apply the rules, score, and write the shortlist.

run_screen() is a pure function of (master, fins, bars, asof, cfg), so it can
be tested on synthetic data and re-run offline from the cache.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RULES, Config
from .fundamentals import annual_reports, norm_code
from .metrics import all_metrics
from .universe import base_universe, liquidity

RANKED = {  # metric -> higher is better?
    "roic_median": True,
    "op_margin_median": True,
    "op_margin_std": False,
    "fcf_conversion": True,
    "margin_change": True,
    "sales_cagr": True,
}


def _rule(cond: pd.Series, *inputs: pd.Series) -> pd.Series:
    """True / False, or <NA> where an input metric is missing."""
    missing = np.logical_or.reduce([i.isna().to_numpy() for i in inputs])
    return pd.Series(pd.arrays.BooleanArray(cond.to_numpy(dtype=bool), missing), index=cond.index)


# rule id -> the Config fields it reads. The backtest's threshold grid caches a
# rule's result per distinct value of these fields, so keep this list complete
# (tests/test_backtest.py checks it).
RULE_FIELDS: dict[str, tuple[str, ...]] = {
    "high_roic": ("min_roic_median", "min_share_years_above_floor"),
    "steady_margin": ("min_op_margin_median", "max_op_margin_std"),
    "pricing_power": ("min_margin_change",),
    "cash_conversion": ("min_fcf_conversion",),
    "runway": ("min_sales_cagr",),
    "clean_balance_sheet": ("min_equity_ratio",),
    "few_losses": ("max_loss_years",),
}


def rule_result(rule: str, m: pd.DataFrame, cfg: Config) -> pd.Series:
    if rule == "high_roic":
        return _rule((m["roic_median"] >= cfg.min_roic_median)
                     & (m["roic_share_above_floor"] >= cfg.min_share_years_above_floor),
                     m["roic_median"], m["roic_share_above_floor"])
    if rule == "steady_margin":
        return _rule((m["op_margin_median"] >= cfg.min_op_margin_median)
                     & (m["op_margin_std"] <= cfg.max_op_margin_std),
                     m["op_margin_median"], m["op_margin_std"])
    if rule == "pricing_power":
        return _rule(m["margin_change"] >= cfg.min_margin_change, m["margin_change"])
    if rule == "cash_conversion":
        return _rule(m["fcf_conversion"] >= cfg.min_fcf_conversion, m["fcf_conversion"])
    if rule == "runway":
        return _rule(m["sales_cagr"] >= cfg.min_sales_cagr, m["sales_cagr"])
    if rule == "clean_balance_sheet":
        return _rule(m["equity_ratio"] >= cfg.min_equity_ratio, m["equity_ratio"])
    if rule == "few_losses":
        return _rule(m["loss_years"] <= cfg.max_loss_years, m["loss_years"])
    raise KeyError(rule)


def evaluate_rules(m: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    r = pd.DataFrame({rule: rule_result(rule, m, cfg) for rule in RULES}, index=m.index)
    assert list(r.columns) == list(RULE_FIELDS)
    return r


def quality_score(m: pd.DataFrame) -> pd.Series:
    """0-100: average percentile rank across the moat metrics (NaNs skipped)."""
    ranks = []
    for col, higher in RANKED.items():
        ranks.append(m[col].rank(pct=True, ascending=higher))
    return (pd.concat(ranks, axis=1).mean(axis=1) * 100).round(1)


def screen_metrics(master: pd.DataFrame, fins: pd.DataFrame, bars: pd.DataFrame,
                   asof: str, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Universe and per-company metrics. Nothing here depends on the rule thresholds,
    so the backtest computes it once per date and re-applies thresholds cheaply."""
    funnel: dict[str, int | str] = {"listed": len(master)}

    uni = base_universe(master, cfg, funnel)

    liq = liquidity(bars, asof, cfg)
    uni = uni.merge(liq, on="code", how="left")
    if liq.empty:
        funnel["liquid"] = "skipped (no price data)"
    else:
        uni = uni[uni["avg_traded_value"] >= cfg.min_avg_traded_value]
        funnel["liquid"] = len(uni)
    uni = uni.reset_index(drop=True)

    annual = annual_reports(fins, asof)
    m = all_metrics(annual, uni["code"].tolist(), cfg)
    return uni.merge(m, on="code", how="left"), funnel


def pass_mask(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """True where apply_rules() gives status "pass". A rule in cfg.optional_rules
    with a missing input doesn't count against a company."""
    ok = (df["n_years"] >= cfg.min_years).to_numpy()
    for rule, res in evaluate_rules(df, cfg).items():
        ok = ok & res.to_numpy(dtype=bool, na_value=rule in cfg.optional_rules)
    return pd.Series(ok, index=df.index)


def apply_rules(df: pd.DataFrame, cfg: Config, funnel: dict | None = None) -> pd.DataFrame:
    """Rules, status and score on the output of screen_metrics()."""
    funnel = {} if funnel is None else funnel
    enough = df["n_years"] >= cfg.min_years
    rules = evaluate_rules(df, cfg)
    df = pd.concat([df, rules.add_prefix("rule_")], axis=1)

    required = [c for c in rules.columns if c not in cfg.optional_rules]
    passed = rules.eq(True).sum(axis=1)
    failed = rules.eq(False).sum(axis=1)
    missing = rules[required].isna().sum(axis=1)
    df["rules_passed"] = passed
    df["failed_rules"] = rules.apply(
        lambda row: ", ".join([k for k, v in row.items() if v is False or v is np.False_]
                              + [f"{k}?" for k, v in row.items() if pd.isna(v)]), axis=1)

    status = np.where(~enough, "not_enough_data",
             np.where((failed == 0) & (missing == 0), "pass",
             np.where(failed + missing <= cfg.near_miss_fails, "near_miss", "fail")))
    df["status"] = status

    df["quality_score"] = np.nan
    df.loc[enough, "quality_score"] = quality_score(df.loc[enough])
    df["market_cap"] = df["last_close"] * df["shares_out"]

    funnel["enough_history"] = int(enough.sum())
    funnel["near_miss"] = int((df["status"] == "near_miss").sum())
    funnel["pass"] = int((df["status"] == "pass").sum())

    order = {"pass": 0, "near_miss": 1, "fail": 2, "not_enough_data": 3}
    df = df.assign(_o=df["status"].map(order)).sort_values(
        ["_o", "quality_score"], ascending=[True, False]).drop(columns="_o")
    lead = ["code", "name", "name_en", "s33_name", "status", "quality_score", "rules_passed",
            "failed_rules", "market_cap", "avg_traded_value", "last_close"]
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest].reset_index(drop=True)


def run_screen(master: pd.DataFrame, fins: pd.DataFrame, bars: pd.DataFrame,
               asof: str, cfg: Config) -> tuple[pd.DataFrame, dict]:
    df, funnel = screen_metrics(master, fins, bars, asof, cfg)
    return apply_rules(df, cfg, funnel), funnel


def known_moat_check(result: pd.DataFrame, master: pd.DataFrame, known: list[str]) -> pd.DataFrame:
    """Where did each company you believe has a moat end up?"""
    rows = []
    by_code = result.set_index("code")
    names = master.set_index("code")["name"].to_dict()
    for code in known:
        if code in by_code.index:
            r = by_code.loc[code]
            rows.append({"code": code, "name": r["name"], "status": r["status"],
                         "failed_rules": r["failed_rules"]})
        elif code in names:
            rows.append({"code": code, "name": names[code],
                         "status": "dropped before scoring (market, sector or liquidity)",
                         "failed_rules": ""})
        else:
            rows.append({"code": code, "name": "?", "status": "not in master list",
                         "failed_rules": ""})
    return pd.DataFrame(rows)


def read_known(path: str | None) -> list[str]:
    if not path:
        return []
    codes = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            codes.append(norm_code(line.split()[0]))
    return codes


# ---------------------------------------------------------------- output

def _pct(x) -> str:
    return "" if pd.isna(x) else f"{x * 100:.1f}%"


def _oku(x) -> str:
    return "" if pd.isna(x) else f"{x / 1e8:,.0f}"


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _view(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "code": df["code"].str[:4],
        "name": df["name"],
        "sector": df["s33_name"],
        "score": df["quality_score"],
        "ROIC*": df["roic_median"].map(_pct),
        "op margin": df["op_margin_median"].map(_pct),
        "margin chg": df["margin_change"].map(_pct),
        "FCF conv": df["fcf_conversion"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}"),
        "sales CAGR": df["sales_cagr"].map(_pct),
        "equity ratio": df["equity_ratio"].map(_pct),
        "mkt cap (億円)": df["market_cap"].map(_oku),
        "failed": df["failed_rules"],
    })


def write_outputs(result: pd.DataFrame, funnel: dict, asof: str, cfg: Config,
                  known: pd.DataFrame | None = None, tag: str = "") -> dict[str, Path]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}{asof}"
    paths = {
        "all": out / f"screen_{stem}.csv",
        "shortlist": out / f"shortlist_{stem}.csv",
        "report": out / f"report_{stem}.md",
    }
    result.to_csv(paths["all"], index=False, encoding="utf-8-sig")
    result[result["status"] == "pass"].to_csv(paths["shortlist"], index=False, encoding="utf-8-sig")

    passed = result[result["status"] == "pass"]
    near = result[result["status"] == "near_miss"]
    md = [f"# Moat screen, as of {asof}\n\n",
          "Phase 1: numbers only. Every figure was disclosed before the screen date.\n\n",
          "## Funnel\n\n",
          _table(pd.DataFrame({"stage": list(funnel), "companies": list(funnel.values())})),
          f"\n## Shortlist ({len(passed)})\n\n",
          "ROIC* is after-tax operating profit over non-cash assets, a conservative stand-in "
          "for ROIC. Score is the average percentile rank across the moat metrics.\n\n",
          _table(_view(passed)),
          f"\n## Near misses ({len(near)}, top 30)\n\n",
          "Failed one rule. Worth a look by hand: a single bad year can trip a rule.\n\n",
          _table(_view(near.head(30)))]
    if known is not None and not known.empty:
        hit = (known["status"] == "pass").sum()
        md += [f"\n## Your known-moat list: {hit} of {len(known)} passed\n\n",
               "If most of these fail, the thresholds are too strict or measure the wrong thing.\n\n",
               _table(known)]
    rules = pd.DataFrame([{"rule": k, "checks": v[0], "Hohn's rule": v[1]} for k, v in RULES.items()])
    md += ["\n## Rules\n\n", _table(rules), "\n## Thresholds\n\n", "```\n"]
    phase1 = list(asdict(cfg))[:list(asdict(cfg)).index("base_url")]  # fields above J-Quants
    md += [f"{k} = {v}\n" for k, v in asdict(cfg).items() if k in phase1]
    md += ["```\n"]
    paths["report"].write_text("".join(md), encoding="utf-8")
    return paths
