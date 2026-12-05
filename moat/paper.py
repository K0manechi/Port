"""Phase 4: the paper portfolio.

Phase 2 can't be backtested: the model knows what happened after any past
filing. So the method is judged going forward, on paper. This module keeps
that record:

- paper/ledger.csv: every trade. Rows are appended, never rewritten.
- paper/snapshots/: the Phase 3 candidate table and portfolio of each review.
- a report that marks the book to market against the TOPIX ETF, and follows
  every group of candidates from each review (bought, scored but not bought,
  stopped at the price check, stopped at quality, Phase 2 strong / possible /
  weak) to see which gates earn their keep.

Trades fill at the close of the first trading day after the review date.
Returns are price only, for the book and the TOPIX ETF alike.

Share counts and split-adjusted prices: J-Quants' AdjC is on the share basis
of the latest day in a download, so past adjusted closes change after a
split. The book stores real shares and real closes, and every calculation
converts them with close / AdjC from one download. A "unit" below is one
share on that latest basis, so a split never changes the number of units.
"""

from __future__ import annotations

import calendar
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .phase3 import _md, _p
from .portfolio import changes

LEDGER_COLS = ["review", "trade_date", "code", "name", "side", "shares", "price", "amount", "fee",
               "cash_after", "position_after", "note"]
NUMERIC = ["shares", "price", "amount", "fee", "cash_after", "position_after"]
QUALITY_STAGES = ["Step 1: operating ROIC", "Step 2: earnings quality"]


class PaperError(RuntimeError):
    pass


# ---------------------------------------------------------------- prices

class Panel:
    """Closes (what you trade at) and adjusted closes (what returns use), date x code."""

    def __init__(self, prices: pd.DataFrame, upto=None):
        p = prices
        if upto is not None and not p.empty:
            p = p[p["date"] <= pd.Timestamp(upto)]
        if p.empty:
            self.close = pd.DataFrame(index=pd.DatetimeIndex([]))
            self.adj = pd.DataFrame(index=pd.DatetimeIndex([]))
        else:
            self.close = p.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
            self.adj = p.pivot_table(index="date", columns="code", values="adj", aggfunc="last").sort_index()
        self.dates = self.close.index

    def _at(self, frame: pd.DataFrame, code: str, day) -> float:
        try:
            v = frame.at[pd.Timestamp(day), code]
        except KeyError:
            return float("nan")
        return float(v) if pd.notna(v) else float("nan")

    def close_on(self, code: str, day) -> float:
        return self._at(self.close, code, day)

    def last_close(self, code: str, day) -> float:
        """Last close on or before day: a halted stock keeps its last price."""
        if code not in self.close.columns:
            return float("nan")
        s = self.close[code].loc[:pd.Timestamp(day)].dropna()
        return float(s.iloc[-1]) if len(s) else float("nan")

    def ratio(self, code: str, day, last: bool = False) -> float:
        """close / adjusted close on day (or the last day with both, if last). 1 when unknown."""
        if code not in self.close.columns:
            return 1.0
        c = self.close[code].loc[:pd.Timestamp(day)]
        a = self.adj[code].loc[:pd.Timestamp(day)]
        ok = c.notna() & a.notna() & (a > 0) & (c > 0)
        if not last:
            ok = ok & (ok.index == pd.Timestamp(day))
        if not ok.any():
            return 1.0
        i = ok[ok].index[-1]
        return float(c[i] / a[i])

    def first_day_after(self, asof, code: str | None = None):
        days = self.close[code].dropna().index if code in self.close.columns else self.dates
        after = days[days > pd.Timestamp(asof)]
        return after[0] if len(after) else None


def fill_date(panel: Panel, asof, cfg: Config) -> pd.Timestamp:
    """The first trading day after asof, by the market proxy's calendar where it has prices."""
    day = panel.first_day_after(asof, cfg.market_proxy)
    if day is None:
        raise PaperError(f"no prices after {asof} yet. Trades fill at the first close after the review "
                         "date, so run this once the next trading day has closed.")
    return day


# ---------------------------------------------------------------- the book

def _trades(ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger[ledger["side"].isin(["buy", "sell"])]


def unit_changes(ledger: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Signed units by trade date (rows) and code (columns). A full exit takes units to exactly 0."""
    cum: dict[str, float] = {}
    rows = []
    for _, t in _trades(ledger).iterrows():
        code, day = t["code"], pd.Timestamp(t["trade_date"])
        u = float(t["shares"]) * panel.ratio(code, day)
        if t["side"] == "sell":
            u = -cum.get(code, 0.0) if float(t["position_after"]) <= 0 else -u
        cum[code] = cum.get(code, 0.0) + u
        rows.append((day, code, u))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["date", "code", "units"])
    return df.pivot_table(index="date", columns="code", values="units", aggfunc="sum")


def units_held(ledger: pd.DataFrame, panel: Panel, day) -> pd.Series:
    ch = unit_changes(ledger, panel)
    if ch.empty:
        return pd.Series(dtype=float)
    u = ch[ch.index <= pd.Timestamp(day)].sum()
    return u[u.abs() > 1e-9]


def shares_held(ledger: pd.DataFrame, panel: Panel, day) -> dict[str, int]:
    """Real shares on day, after any splits since they were bought."""
    out = {}
    for code, u in units_held(ledger, panel, day).items():
        s = int(round(u / panel.ratio(code, day, last=True)))
        if s > 0:
            out[code] = s
    return out


def holding_codes(ledger: pd.DataFrame) -> set[str]:
    """Codes the book holds now, from the ledger alone (for Phase 3's --previous)."""
    t = _trades(ledger)
    if t.empty:
        return set()
    last = t.groupby("code").tail(1)
    return set(last.loc[last["position_after"].astype(float) > 0, "code"])


def _row(review, day, code, name, side, shares, price, amount, fee, cash, pos, note) -> dict:
    return {"review": str(review), "trade_date": pd.Timestamp(day).date().isoformat(), "code": code,
            "name": name, "side": side, "shares": int(shares), "price": price, "amount": round(amount, 2),
            "fee": round(fee, 2), "cash_after": round(cash, 2), "position_after": int(pos), "note": note}


def rebalance(ledger: pd.DataFrame, target: pd.DataFrame, panel: Panel, asof: str, cfg: Config,
              notes: dict[str, str] | None = None, off_cycle: bool = False) -> pd.DataFrame:
    """The trades that take the book to the target weights at the first close after asof.

    target needs code, name, target_weight. Sells go first, then buys from the
    biggest target weight down while the cash lasts. A holding that stays in
    the portfolio is left alone unless its weight is more than drift_band off
    target. Hohn trades rarely.
    """
    notes = notes or {}
    day = fill_date(panel, asof, cfg)
    suffix = "; off-cycle review" if off_cycle else ""
    cash = float(ledger["cash_after"].iloc[-1]) if len(ledger) else 0.0
    cur = shares_held(ledger, panel, day)
    names = {c: n for c, n in zip(ledger["code"], ledger["name"]) if c}
    names.update(zip(target["code"], target["name"]))
    w = {c: float(x) for c, x in zip(target["code"], target["target_weight"]) if float(x) > 0}
    px = {c: panel.close_on(c, day) for c in set(cur) | set(w)}
    value = cash + sum(s * panel.last_close(c, day) for c, s in cur.items())

    want: dict[str, int] = {}
    for c, wt in w.items():
        p = px[c]
        if not p > 0:
            want[c] = cur.get(c, 0)
            continue
        want[c] = math.floor(wt * value / (p * cfg.lot_size)) * cfg.lot_size
        if c in cur and abs(cur[c] * p / value - wt) <= cfg.drift_band:
            want[c] = cur[c]  # kept, close enough to target
    for c in cur:
        want.setdefault(c, 0)

    rows: list[dict] = []
    rate = cfg.fee_bps / 1e4

    def skip(c, why):
        rows.append(_row(asof, day, c, names.get(c, ""), "skip", 0, float("nan"), 0.0, 0.0, cash,
                         cur.get(c, 0), why + suffix))

    for c in sorted(cur):
        n = cur[c] - want[c]
        if n <= 0:
            continue
        p = px.get(c, float("nan"))
        if not p > 0:
            skip(c, "no close on the fill date, not sold")
            continue
        amount = n * p
        cash += amount - amount * rate
        why = notes.get(c) or ("not in the new portfolio" if want[c] == 0 else "trimmed to target weight")
        rows.append(_row(asof, day, c, names.get(c, ""), "sell", n, p, amount, amount * rate, cash,
                         cur[c] - n, why + suffix))

    for c in sorted(w, key=lambda k: (-w[k], k)):
        need = want[c] - cur.get(c, 0)
        if need <= 0:
            continue
        p = px[c]
        if not p > 0:
            skip(c, "no close on the fill date, not bought")
            continue
        lot_cost = p * cfg.lot_size * (1 + rate)
        n = min(need, int(cash // lot_cost) * cfg.lot_size if cash > 0 else 0)
        if n <= 0:
            skip(c, f"cash short, wanted {need} shares")
            continue
        amount = n * p
        cash -= amount + amount * rate
        why = "new name" if c not in cur else "topped up to target weight"
        if n < need:
            why += f"; cash short, bought {n} of {need}"
        rows.append(_row(asof, day, c, names.get(c, ""), "buy", n, p, amount, amount * rate, cash,
                         cur.get(c, 0) + n, why + suffix))
    return pd.DataFrame(rows, columns=LEDGER_COLS)


def review_book(ledger: pd.DataFrame, target: pd.DataFrame, panel: Panel, asof: str, cfg: Config,
                notes: dict[str, str] | None = None, off_cycle: bool = False) -> pd.DataFrame:
    """A review: one marker row, so a review with no trades is still on record, then the trades."""
    day = fill_date(panel, asof, cfg)
    trades = rebalance(ledger, target, panel, asof, cfg, notes, off_cycle)
    n = int(trades["side"].isin(["buy", "sell"]).sum())
    what = "off-cycle review" if off_cycle else f"{calendar.month_name[cfg.review_month]} review"
    mark = pd.DataFrame([_row(asof, day, "", "", "review", 0, float("nan"), 0.0, 0.0,
                              float(ledger["cash_after"].iloc[-1]), 0,
                              f"{what}, {n} trade{'s' if n != 1 else ''}")], columns=LEDGER_COLS)
    return pd.concat([mark, trades], ignore_index=True) if len(trades) else mark


def start_book(target: pd.DataFrame, panel: Panel, asof: str, capital: float, cfg: Config) -> pd.DataFrame:
    """A new ledger: the deposit, then the buys, all at the first close after asof."""
    day = fill_date(panel, asof, cfg)
    dep = pd.DataFrame([_row(asof, day, "", "", "deposit", 0, float("nan"), capital, 0.0, capital, 0,
                             "paper book opened")], columns=LEDGER_COLS)
    buys = rebalance(dep, target, panel, asof, cfg)
    return pd.concat([dep, buys], ignore_index=True) if len(buys) else dep


def check_review(ledger: pd.DataFrame, asof: str, cfg: Config, off_cycle: bool = False) -> None:
    """Reviews come once a year, in review_month, after the last one."""
    if ledger.empty:
        raise PaperError("no paper book yet. Open one with `python -m moat paper start --asof <date>`.")
    a = pd.Timestamp(asof)
    last_review = pd.Timestamp(ledger["review"].iloc[-1])
    last_trade = pd.Timestamp(ledger["trade_date"].max())
    if a <= last_review or a < last_trade:
        raise PaperError(f"review date {asof} must come after the last review ({last_review.date()}) "
                         f"and its trades ({last_trade.date()}).")
    if off_cycle:
        return
    month = calendar.month_name[cfg.review_month]
    if a.month != cfg.review_month:
        raise PaperError(f"reviews happen in {month}, once the 有報 are out. {asof} is off cycle. "
                         "Pass --off-cycle to review anyway; the ledger will say so.")
    done = {pd.Timestamp(r) for r in ledger["review"].unique()}
    if any(r.year == a.year and r.month == cfg.review_month for r in done):
        raise PaperError(f"the book was already reviewed in {month} {a.year}. "
                         "Pass --off-cycle for a second review; the ledger will say so.")


def check_previous_used(held: set[str], table: pd.DataFrame) -> None:
    """Phase 3 must have known what the book holds, or the holder bonus and sell triggers never ran."""
    if "incumbent" not in table.columns:
        return
    seen = table[table["code"].isin(held)]
    if len(seen) and not (seen["incumbent"].astype(str).str.lower() == "true").any():
        raise PaperError("this Phase 3 run didn't know what the book holds, so the holder bonus and the "
                         "sell triggers never ran. Re-run `python -m moat portfolio` with "
                         "`--previous paper` for the same date, then review.")


def sell_notes(held: set[str], target_codes, table: pd.DataFrame) -> dict[str, str]:
    """Why each holding leaves, in Phase 3's words."""
    t = table.copy()
    for c in ("forced_sell", "stage"):
        if c in t.columns:
            t[c] = t[c].fillna("")
    ch = changes(set(held), [c for c in target_codes if c in set(t["code"])], t)
    gone = ch[ch["change"] == "removed"]
    return dict(zip(gone["code"], gone["why"]))


# ---------------------------------------------------------------- files

def _ledger_path(cfg: Config) -> Path:
    return Path(cfg.paper_dir, "ledger.csv")


def load_ledger(cfg: Config) -> pd.DataFrame:
    p = _ledger_path(cfg)
    if not p.exists():
        return pd.DataFrame(columns=LEDGER_COLS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    return df[LEDGER_COLS]


def append_ledger(cfg: Config, rows: pd.DataFrame) -> Path:
    """Append rows. The file is only ever added to, so git shows any later edit."""
    p = _ledger_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = rows[LEDGER_COLS]
    if p.exists():
        with p.open("a", encoding="utf-8", newline="") as f:
            rows.to_csv(f, index=False, header=False)
    else:
        tmp = p.with_suffix(".tmp")
        rows.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(p)
    return p


def save_snapshot(cfg: Config, asof: str, table: pd.DataFrame, portfolio: pd.DataFrame) -> None:
    d = Path(cfg.paper_dir, "snapshots")
    paths = {"candidates": d / f"candidates_{asof}.csv", "portfolio": d / f"portfolio_{asof}.csv"}
    for p in paths.values():
        if p.exists():
            raise PaperError(f"{p} already exists. Each review is recorded once.")
    d.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths["candidates"], index=False, encoding="utf-8-sig")
    portfolio.to_csv(paths["portfolio"], index=False, encoding="utf-8-sig")


def load_snapshots(cfg: Config) -> list[dict]:
    d = Path(cfg.paper_dir, "snapshots")
    out = []
    for p in sorted(d.glob("candidates_*.csv")) if d.exists() else []:
        asof = p.stem.split("_", 1)[1]
        port = d / f"portfolio_{asof}.csv"
        codes = pd.read_csv(port, dtype={"code": str}, encoding="utf-8-sig")["code"].tolist() if port.exists() else []
        out.append({"asof": asof, "table": pd.read_csv(p, dtype={"code": str}, encoding="utf-8-sig"),
                    "portfolio": codes})
    return out


def load_portfolio_outputs(cfg: Config, asof: str, tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    port = Path(cfg.out_dir, f"portfolio_{tag}{asof}.csv")
    table = Path(cfg.out_dir, f"portfolio_candidates_{tag}{asof}.csv")
    for p in (port, table):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing. Run `python -m moat portfolio --asof {asof}` first.")
    return (pd.read_csv(port, dtype={"code": str}, encoding="utf-8-sig"),
            pd.read_csv(table, dtype={"code": str}, encoding="utf-8-sig"))


# ---------------------------------------------------------------- marking

def value_series(ledger: pd.DataFrame, panel: Panel, cfg: Config, end=None) -> pd.DataFrame:
    """Daily cash, positions, book value and the TOPIX ETF bought with the same capital."""
    cols = ["date", "cash", "positions", "value", "bench"]
    start = pd.Timestamp(ledger["trade_date"].iloc[0])
    dates = panel.dates[panel.dates >= start]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    if len(dates) == 0:
        return pd.DataFrame(columns=cols)
    ch = unit_changes(ledger, panel)
    if ch.empty:
        pos = pd.Series(0.0, index=dates)
    else:
        units = ch.reindex(ch.index.union(dates)).fillna(0.0).cumsum().reindex(dates)
        adj = panel.adj.reindex(columns=units.columns).ffill().reindex(dates)
        pos = (units * adj).sum(axis=1)
    led = ledger.assign(_d=pd.to_datetime(ledger["trade_date"]))
    cash_s = led.groupby("_d")["cash_after"].last()
    cash = cash_s.reindex(cash_s.index.union(dates)).ffill().reindex(dates)
    capital = float(ledger.loc[ledger["side"] == "deposit", "amount"].sum())
    bench = pd.Series(np.nan, index=dates)
    if cfg.market_proxy in panel.adj.columns:
        b = panel.adj[cfg.market_proxy].ffill().reindex(dates)
        if b.notna().any():
            bench = capital * b / b.dropna().iloc[0]
    return pd.DataFrame({"date": dates, "cash": cash.values, "positions": pos.values,
                         "value": (cash + pos).values, "bench": bench.values})


def _fwd(panel: Panel, code: str, day, end) -> float:
    """Price return from the first close on or after day to the last close on or before end."""
    if code not in panel.adj.columns:
        return float("nan")
    s = panel.adj[code].loc[pd.Timestamp(day):pd.Timestamp(end)].dropna()
    return float(s.iloc[-1] / s.iloc[0] - 1) if len(s) >= 2 and s.iloc[0] > 0 else float("nan")


def _groups(t: pd.DataFrame, bought: set[str]) -> list[tuple[str, list[str]]]:
    code = t["code"].astype(str)
    stage = t["stage"].astype(str) if "stage" in t.columns else pd.Series("", index=t.index)
    verdict = t["verdict"].astype(str) if "verdict" in t.columns else pd.Series("", index=t.index)
    eligible = (t["eligible"].astype(str).str.lower() == "true") if "eligible" in t.columns \
        else pd.Series(False, index=t.index)
    inb = code.isin(bought)
    return [
        ("bought", code[inb].tolist()),
        ("scored, not bought", code[eligible & ~inb].tolist()),
        ("stopped at Step 3: price", code[stage == "Step 3: price"].tolist()),
        ("stopped at Steps 1-2: quality", code[stage.isin(QUALITY_STAGES)].tolist()),
        ("Phase 2 strong", code[verdict == "strong"].tolist()),
        ("Phase 2 possible", code[verdict == "possible"].tolist()),
        ("Phase 2 weak", code[verdict == "weak"].tolist()),
    ]


def scorecard(snapshots: list[dict], panel: Panel, end, cfg: Config) -> list[dict]:
    """Each review's candidates, by group, followed from the first close after the review."""
    out = []
    for snap in snapshots:
        day = panel.first_day_after(snap["asof"], cfg.market_proxy)
        if day is None or day > pd.Timestamp(end):
            continue
        bench = _fwd(panel, cfg.market_proxy, day, end)
        rows = []
        for name, codes in _groups(snap["table"], set(snap["portfolio"])):
            rets = [r for r in (_fwd(panel, c, day, end) for c in codes) if not math.isnan(r)]
            mean = statistics.mean(rets) if rets else float("nan")
            rows.append({"group": name, "names": len(codes), "with prices": len(rets),
                         "mean": _p(mean), "median": _p(statistics.median(rets) if rets else float("nan")),
                         "mean minus TOPIX ETF": _p(mean - bench)})
        out.append({"asof": snap["asof"], "fill": day.date().isoformat(), "bench": bench,
                    "table": pd.DataFrame(rows)})
    return out


def _yen(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.0f}"


def build_report(ledger: pd.DataFrame, panel: Panel, date: str, snapshots: list[dict], cfg: Config) -> dict:
    """Everything the report shows, marked with closes up to and including date."""
    end = pd.Timestamp(date)
    vs = value_series(ledger, panel, cfg, end)
    if vs.empty:
        raise PaperError(f"no prices between the first fill ({ledger['trade_date'].iloc[0]}) and {date}.")
    v = vs.set_index("date")
    last = v.index[-1]
    capital = float(ledger.loc[ledger["side"] == "deposit", "amount"].sum())
    years = (last - v.index[0]).days / 365.25

    def ret(s, frm):
        return float(s.iloc[-1] / s.loc[frm] - 1) if frm in s.index and s.loc[frm] > 0 else float("nan")

    def ann(r):
        return (1 + r) ** (1 / years) - 1 if years >= 1 and not math.isnan(r) else float("nan")

    def drop(s):
        s = s.dropna()
        return float((s / s.cummax() - 1).min()) if len(s) else float("nan")

    first = v.index[0]
    last_review = ledger["review"].iloc[-1]
    lr_day = pd.Timestamp(ledger.loc[ledger["review"] == last_review, "trade_date"].iloc[0])
    lines = [("return since the first fill", ret(v["value"], first), ret(v["bench"], first)),
             ("a year, annualised", ann(ret(v["value"], first)), ann(ret(v["bench"], first))),
             (f"since the last review ({last_review})", ret(v["value"], lr_day), ret(v["bench"], lr_day)),
             ("worst fall from a high", drop(v["value"]), drop(v["bench"]))]
    summary = pd.DataFrame([{"": k, "book": _p(a), "TOPIX ETF (1306)": _p(b), "difference": _p(a - b)}
                            for k, a, b in lines])

    held = shares_held(ledger, panel, last)
    units = units_held(ledger, panel, last)
    value_now = {c: float(u * panel.adj[c].loc[:last].dropna().iloc[-1]) for c, u in units.items()
                 if c in panel.adj.columns and panel.adj[c].loc[:last].notna().any()}
    facts = pd.DataFrame([
        {"": "opened", "value": f"{ledger['review'].iloc[0]} (first fill {ledger['trade_date'].iloc[0]})"},
        {"": "priced to", "value": last.date().isoformat()},
        {"": "capital", "value": _yen(capital)},
        {"": "book value", "value": _yen(v["value"].iloc[-1])},
        {"": "cash", "value": _yen(v["cash"].iloc[-1])},
        {"": "names held", "value": str(len(held))},
        {"": "reviews", "value": str(ledger["review"].nunique())},
    ])

    trades = _trades(ledger)
    names = dict(zip(trades["code"], trades["name"]))
    since: dict[str, str] = {}
    for _, t in trades.iterrows():  # first buy of the current position
        if t["side"] == "buy" and t["code"] not in since:
            since[t["code"]] = t["trade_date"]
        if t["side"] == "sell" and float(t["position_after"]) <= 0:
            since.pop(t["code"], None)
    total = float(v["value"].iloc[-1])
    holdings = pd.DataFrame([{
        "code": c[:4], "name": names.get(c, ""), "shares": f"{s:,}", "last close": _yen(panel.last_close(c, last)),
        "value (yen)": _yen(value_now.get(c)), "weight": _p(value_now.get(c, float("nan")) / total),
        "held since": since.get(c, ""),
    } for c, s in sorted(held.items(), key=lambda kv: -value_now.get(kv[0], 0.0))])

    pnl_rows = []
    for c, g in trades.groupby("code"):
        paid = float((g.loc[g["side"] == "buy", "amount"] + g.loc[g["side"] == "buy", "fee"]).sum())
        got = float((g.loc[g["side"] == "sell", "amount"] - g.loc[g["side"] == "sell", "fee"]).sum())
        now = value_now.get(c, 0.0)
        pnl = got + now - paid
        pnl_rows.append({"code": c[:4], "name": names.get(c, ""), "status": "held" if c in held else "sold",
                         "first bought": g["trade_date"].iloc[0], "paid (yen)": _yen(paid),
                         "sold + value now (yen)": _yen(got + now), "P&L (yen)": _yen(pnl),
                         "return": _p(pnl / paid if paid else float("nan")), "_pnl": pnl})
    pnl_table = pd.DataFrame(pnl_rows)
    if len(pnl_table):
        pnl_table = pnl_table.sort_values("_pnl", ascending=False).drop(columns="_pnl")

    review_rows = []
    for r in ledger["review"].unique():
        g = ledger[ledger["review"] == r]
        day = pd.Timestamp(g["trade_date"].iloc[0])
        bought = float(g.loc[g["side"] == "buy", "amount"].sum())
        sold = float(g.loc[g["side"] == "sell", "amount"].sum())
        book = float(v["value"].loc[day]) if day in v.index else float("nan")
        review_rows.append({"review": r, "filled": day.date().isoformat(),
                            "trades": int(g["side"].isin(["buy", "sell"]).sum()),
                            "bought (yen)": _yen(bought), "sold (yen)": _yen(sold),
                            "fees (yen)": _yen(float(g["fee"].sum())),
                            "turnover": _p(min(bought, sold) / book if book > 0 else float("nan")),
                            "off cycle": "yes" if g["note"].str.contains("off-cycle").any() else ""})

    m = v[["value", "bench"]].resample("ME").last().dropna(how="all")
    monthly = pd.DataFrame({"month": m.index.strftime("%Y-%m"),
                            "book": (m["value"] / capital * 100).round(1).values,
                            "TOPIX ETF": (m["bench"] / capital * 100).round(1).values})
    monthly["difference"] = (monthly["book"] - monthly["TOPIX ETF"]).round(1)

    lt = ledger[ledger["review"] == last_review]
    lt = lt[lt["side"] != "deposit"]
    last_trades = pd.DataFrame({"code": lt["code"].str[:4], "name": lt["name"], "side": lt["side"],
                                "shares": lt["shares"].map(lambda x: f"{int(x):,}"),
                                "price": lt["price"].map(lambda x: "" if pd.isna(x) else f"{x:,.1f}"),
                                "why": lt["note"]})

    return {"date": date, "end": last, "series": vs, "summary": summary, "facts": facts,
            "holdings": holdings, "pnl": pnl_table, "reviews": pd.DataFrame(review_rows),
            "monthly": monthly, "last_review": last_review, "last_trades": last_trades,
            "scorecard": scorecard(snapshots, panel, last, cfg)}


def write_paper_report(rep: dict, cfg: Config, tag: str = "") -> dict[str, Path]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    date = rep["date"]
    paths = {"report": out / f"paper_report_{tag}{date}.md", "value": out / f"paper_value_{tag}{date}.csv"}
    rep["series"].to_csv(paths["value"], index=False, encoding="utf-8-sig")
    md = [f"# Paper portfolio, marked to {date}\n\n",
          "Phase 4: each review's portfolio is bought on paper at the first close after the review date "
          f"and held until the next {calendar.month_name[cfg.review_month]}. Returns are price only, for "
          f"the book and the TOPIX ETF (1306) alike, so dividends are left out of both. Every trade pays "
          f"{cfg.fee_bps:g} bp.\n\n",
          "## Summary\n\n", _md(rep["facts"]), "\n", _md(rep["summary"]),
          "\n## Holdings\n\n", _md(rep["holdings"]),
          "\n## Every name held so far\n\n",
          "P&L is what selling brought in plus what is still held, minus what was paid, fees included.\n\n",
          _md(rep["pnl"]),
          "\n## Reviews\n\n",
          "Turnover is the smaller of bought and sold, over the book's value on the fill date.\n\n",
          _md(rep["reviews"]),
          f"\n## Trades at the last review ({rep['last_review']})\n\n", _md(rep["last_trades"]),
          "\n## Month by month\n\n", "Both start at 100 on the first fill.\n\n", _md(rep["monthly"]),
          "\n## Scorecard\n\n",
          "Every candidate from each review, followed from the first close after it. Equal weight, price "
          "only. If the method works, `bought` beats `scored, not bought`, both beat the names stopped at "
          "quality, and Phase 2 strong beats weak. `stopped at Step 3: price` checks the price gate: if "
          "those good businesses keep beating what was bought, the price check is too strict. A year of a "
          "handful of names is mostly noise. Read this after a few Julys.\n\n"]
    if not rep["scorecard"]:
        md.append("_no review has a price after it yet_\n")
    for sc in rep["scorecard"]:
        md += [f"### Review of {sc['asof']}, from {sc['fill']} to {rep['end'].date()}\n\n",
               f"TOPIX ETF over the same days: {_p(sc['bench'])}.\n\n", _md(sc["table"]), "\n"]
    md += ["## Settings\n\n```\n"]
    for k in ("paper_dir", "review_month", "fee_bps", "drift_band", "lot_size", "market_proxy"):
        md.append(f"{k} = {getattr(cfg, k)}\n")
    md.append("```\n")
    paths["report"].write_text("".join(md), encoding="utf-8")
    return paths
