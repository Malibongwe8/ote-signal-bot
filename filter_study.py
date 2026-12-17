"""
Filter-comparison study for the reversal model.
===============================================

The live model fires when 3 parts line up:
    S = liquidity Sweep, F = inverse-FVG retest, T = Trendline break.

This study replays the model at a *lower* confluence (2/3) so it can also see
setups that are MISSING a part, records every setup's features, simulates the
live exit rules, and then compares WIN RATE **and EXPECTANCY (in R)** across
candidate filters — so we can see which filters actually add an edge:

  * TREND DIRECTION          — long vs short
  * HTF-BIAS ALIGNMENT       — trading with vs against the higher-timeframe bias
  * TRENDLINE BREAK          — does having the TL break help? (the key question)
  * COMPONENT PRESENCE       — which of S / F / T actually helps
  * SWEEP side & position    — SSL/BSL, and where the sweep sits vs the inverse FVG
  * SESSION                  — London KZ / NY KZ / Asia / off
  * best 2-way FILTER COMBINATIONS by expectancy

Expectancy is the honest metric: at a 2R target a low win rate can still be
profitable, and a high win rate can still lose money. R per trade:
    WIN = +rr (target/risk, ~2R), LOSS = -1R, BE (scratch) = 0R.

Renders one comparison image and (if given a Telegram token/chat) sends it.

DISCLAIMER: Research / education only. NOT financial advice. Replayed results
are hypothetical and exclude spread, slippage and fees.
"""
import argparse
import itertools
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("ERROR: pip install yfinance", file=sys.stderr)
    sys.exit(1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from signal_scanner import (TF_CONFIG, _is_crypto, _label, find_new_signal,
                            _post_photo, send_telegram_text)

WINDOW = 400
MIN_BARS = 60

DEFAULT_SYMBOLS = [
    "BTC-USD", "ETH-USD", "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X",
    "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "EURJPY=X", "GBPJPY=X", "GC=F",
]


def fetch(symbol, ltf, htf, period):
    df_l = yf.download(symbol, period=period, interval=ltf, progress=False,
                       auto_adjust=True, timeout=20)
    df_h = yf.download(symbol, period=period, interval=htf, progress=False,
                       auto_adjust=True, timeout=20)
    for df in (df_l, df_h):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
    keep = ["open", "high", "low", "close"]
    df_l = df_l[[c for c in keep if c in df_l.columns]].dropna()
    df_h = df_h[[c for c in keep if c in df_h.columns]].dropna()
    return df_l, df_h


def simulate(df, i, sig):
    """Replay live exit rules from bar i+1. Returns (outcome, exit_index)."""
    long = sig["direction"] == "long"
    stop = sig["stop"]
    tp1 = sig.get("tp1")
    tp2 = sig["target"]
    tp1_hit = False
    highs = df["high"].values
    lows = df["low"].values
    for j in range(i + 1, len(df)):
        hi, lo = float(highs[j]), float(lows[j])
        if (lo <= stop) if long else (hi >= stop):
            return ("be" if tp1_hit else "loss"), j
        if (hi >= tp2) if long else (lo <= tp2):
            return "win", j
        if tp1 is not None and not tp1_hit and ((hi >= tp1) if long else (lo <= tp1)):
            tp1_hit = True
            stop = sig["entry"]
    return "open", len(df) - 1


def order_string(sweep_i, ifvg_i, tl_i):
    ev = []
    if sweep_i is not None:
        ev.append((sweep_i, "S"))
    if ifvg_i is not None:
        ev.append((ifvg_i, "F"))
    if tl_i is not None:
        ev.append((tl_i, "T"))
    ev.sort()
    return "".join(t for _, t in ev)


def sweep_vs_fvg(sig):
    sp = sig.get("sweep_price")
    top, bot = sig.get("ifvg_top"), sig.get("ifvg_bottom")
    if sp is None or top is None:
        return None
    if sig["direction"] == "long":
        return "below" if sp < bot else ("inside" if sp <= top else "above")
    return "above" if sp > top else ("inside" if sp >= bot else "below")


def session_of(ts):
    h = pd.Timestamp(ts).hour
    if 7 <= h < 10:
        return "London KZ"
    if 12 <= h < 15:
        return "NY KZ"
    if 0 <= h < 7:
        return "Asia"
    return "off-KZ"


def align_of(bias, direction):
    if bias not in ("bullish", "bearish"):
        return "neutral HTF"
    with_bias = (bias == "bullish" and direction == "long") or \
                (bias == "bearish" and direction == "short")
    return "with HTF" if with_bias else "against HTF"


def collect(symbols, ltf, htf, period, min_confluence, step, today):
    setups = []
    for symbol in symbols:
        try:
            df_l, df_h = fetch(symbol, ltf, htf, period)
        except Exception as e:
            print(f"  (fetch failed {symbol}: {e})", file=sys.stderr)
            continue
        if len(df_l) < MIN_BARS + 5:
            print(f"  (no data {symbol}: {len(df_l)} bars)", flush=True)
            continue
        seen = set()
        n = len(df_l)
        for i in range(MIN_BARS, n, step):
            sub = df_l.iloc[:i + 1]
            ts = sub.index[i]
            sub_h = df_h[df_h.index <= ts]
            if len(sub_h) < 5:
                continue
            try:
                sig = find_new_signal(sub, sub_h, symbol, ltf, 2.0, min_confluence,
                                      window=WINDOW)
            except Exception:
                continue
            if not sig:
                continue
            so, fo, rfo = (sig.get("sweep_offset"), sig.get("ifvg_offset"),
                           sig.get("ifvg_retest_offset"))
            tl = sig.get("trendline")
            sweep_i = (i - so) if so is not None else None
            ifvg_o = (i - fo) if fo is not None else None
            ifvg_i = (i - rfo) if rfo is not None else None
            tl_i = (i - tl["break_offset"]) if tl else None
            key = (symbol, sig["direction"], sweep_i, ifvg_o, tl_i)
            if key in seen:
                continue
            seen.add(key)
            outcome, _ = simulate(df_l, i, sig)

            entry, stop = sig["entry"], sig["stop"]
            risk = abs(entry - stop)
            rr2 = (abs(sig["target"] - entry) / risk) if risk > 0 else 2.0
            expR = rr2 if outcome == "win" else (-1.0 if outcome == "loss" else 0.0)

            parts = set()
            if sweep_i is not None:
                parts.add("S")
            if ifvg_i is not None:
                parts.add("F")
            if tl_i is not None:
                parts.add("T")

            setups.append({
                "symbol": symbol, "label": _label(symbol),
                "direction": sig["direction"],
                "date": str(sig["bar_time"])[:10],
                "today": str(sig["bar_time"])[:10] == today,
                "parts": parts, "n_parts": len(parts),
                "order": order_string(sweep_i, ifvg_i, tl_i),
                "sweep_kind": sig.get("sweep_kind") or "none",
                "sweep_vs_fvg": sweep_vs_fvg(sig),
                "bias": sig.get("htf_bias"),
                "align": align_of(sig.get("htf_bias"), sig["direction"]),
                "session": session_of(sig["bar_time"]),
                "outcome": outcome, "expR": expR, "rr2": rr2,
            })
        print(f"  {symbol}: {n} bars scanned", flush=True)
    return setups


def stats(rows):
    closed = [r for r in rows if r["outcome"] in ("win", "loss", "be")]
    n = len(closed)
    wins = sum(1 for r in closed if r["outcome"] == "win")
    losses = sum(1 for r in closed if r["outcome"] == "loss")
    be = sum(1 for r in closed if r["outcome"] == "be")
    expR = (sum(r["expR"] for r in closed) / n) if n else 0.0
    return {"n": n, "wins": wins, "losses": losses, "be": be,
            "win_rate": (wins / n * 100) if n else 0.0, "expR": expR,
            "open": sum(1 for r in rows if r["outcome"] == "open")}


def by(setups, keyfn, min_n=1):
    groups = {}
    for s in setups:
        k = keyfn(s)
        if k is None:
            continue
        groups.setdefault(k, []).append(s)
    out = {}
    for k, rows in groups.items():
        st = stats(rows)
        if st["n"] >= min_n:
            out[k] = st
    return out


# ---- filter dimensions (used for both the panels and the combo search) ---- #
FEATURES = {
    "dir": lambda s: s["direction"],
    "align": lambda s: s["align"],
    "TL": lambda s: "TL break" if "T" in s["parts"] else "no TL",
    "sweep": lambda s: s["sweep_kind"],
    "sweeppos": lambda s: s["sweep_vs_fvg"],
    "session": lambda s: s["session"],
}


def best_combos(setups, min_n):
    results = []
    for (n1, f1), (n2, f2) in itertools.combinations(FEATURES.items(), 2):
        for v1, v2 in itertools.product(
                {f1(s) for s in setups if f1(s) is not None},
                {f2(s) for s in setups if f2(s) is not None}):
            rows = [s for s in setups if f1(s) == v1 and f2(s) == v2]
            st = stats(rows)
            if st["n"] >= min_n:
                results.append((f"{n1}={v1} + {n2}={v2}", st))
    results.sort(key=lambda kv: kv[1]["expR"], reverse=True)
    return results[:8]


def _bar(ax, data, title, min_n_label=True):
    keys = list(data.keys())
    ax.set_facecolor("#0f1420")
    if not keys:
        ax.text(0.5, 0.5, "no closed samples", ha="center", va="center",
                color="#888", transform=ax.transAxes)
        ax.set_title(title, color="#eee", fontsize=11, fontweight="bold")
        ax.axis("off")
        return
    keys.sort(key=lambda k: data[k]["win_rate"], reverse=True)
    rates = [data[k]["win_rate"] for k in keys]
    y = np.arange(len(keys))
    ax.barh(y, rates, color="#26a69a", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(keys, color="#ddd", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("win rate %", color="#ddd", fontsize=9)
    ax.tick_params(colors="#bbb", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a2e39")
    ax.grid(True, axis="x", color="#1e222d", alpha=0.6)
    ax.set_axisbelow(True)
    for yi, k in zip(y, keys):
        d = data[k]
        ax.text(d["win_rate"] + 1, yi,
                f"{d['win_rate']:.0f}%  n={d['n']}  R{d['expR']:+.2f}",
                color="#eee", va="center", fontsize=8)
    ax.set_title(title, color="#eee", fontsize=11, fontweight="bold")


def render(setups, out_path, period, ltf, today):
    BG = "#0f1420"
    base = stats(setups)
    live = stats([s for s in setups if s["n_parts"] >= 3])
    t3 = [s for s in setups if "T" in s["parts"]]
    t2 = [s for s in setups if "T" not in s["parts"]]
    tl_break = by(setups, FEATURES["TL"], min_n=1)
    align = by(setups, FEATURES["align"], min_n=1)

    fig = plt.figure(figsize=(15, 12.5), dpi=110)
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 1.0, 1.0], hspace=0.55,
                          wspace=0.32)

    # --- Header ---
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axis("off")
    ax0.set_facecolor(BG)
    verdict = []
    for name, data in (("TRENDLINE BREAK", tl_break),
                       ("HTF-BIAS ALIGNMENT", align)):
        best = max(data.items(), key=lambda kv: kv[1]["expR"]) if data else None
        worst = min(data.items(), key=lambda kv: kv[1]["expR"]) if data else None
        if best and worst and best[0] != worst[0]:
            verdict.append(f"  {name}: best '{best[0]}' R{best[1]['expR']:+.2f} "
                           f"vs worst '{worst[0]}' R{worst[1]['expR']:+.2f}")
    txt = (
        "REVERSAL MODEL — FILTER COMPARISON (win rate + expectancy in R)\n"
        f"5m model replayed at min-confluence 2 over the last {period} "
        f"(ltf={ltf}, killzones on)\n\n"
        "R per trade: WIN = +rr (target/risk, ~2R)  |  LOSS = -1R  |  BE = 0R\n"
        "Expectancy (R) is the honest edge measure — a low win rate can still be\n"
        "profitable at 2R, and a high win rate can still lose.\n\n"
        f"  Baseline (all 2/3+ setups): {base['n']} closed | win {base['win_rate']:.1f}%"
        f" | expectancy {base['expR']:+.2f}R\n"
        f"  Live 3/3 (S+F+T):           {live['n']} closed | win {live['win_rate']:.1f}%"
        f" | expectancy {live['expR']:+.2f}R\n\n"
        "Is the trendline break worth requiring?\n"
        f"  WITH TL break: {stats(t3)['n']} closed | win {stats(t3)['win_rate']:.1f}%"
        f" | expectancy {stats(t3)['expR']:+.2f}R\n"
        f"  WITHOUT TL:    {stats(t2)['n']} closed | win {stats(t2)['win_rate']:.1f}%"
        f" | expectancy {stats(t2)['expR']:+.2f}R\n\n"
        + "\n".join(verdict) +
        "\n\n  (S=Sweep, F=inv-FVG, T=Trendline break.)"
    )
    ax0.text(0.01, 0.98, txt, color="#dfe3ea", fontsize=10, va="top",
             ha="left", transform=ax0.transAxes, family="DejaVu Sans Mono")

    _bar(fig.add_subplot(gs[1, 0]), align,
         "Win rate by HTF-BIAS ALIGNMENT (with / against trend)")
    _bar(fig.add_subplot(gs[1, 1]), tl_break,
         "Win rate: TRENDLINE BROKEN vs not")

    parts = {
        "S+F+T (live)": stats([s for s in setups if s["n_parts"] >= 3]),
        "S+T (no IFVG)": stats([s for s in setups if "F" not in s["parts"] and {"S", "T"} <= s["parts"]]),
        "F+T (no sweep)": stats([s for s in setups if "S" not in s["parts"] and {"F", "T"} <= s["parts"]]),
        "S+F (no TL)": stats([s for s in setups if "T" not in s["parts"] and {"S", "F"} <= s["parts"]]),
    }
    parts = {k: v for k, v in parts.items() if v["n"] > 0}
    _bar(fig.add_subplot(gs[2, 0]), parts,
         "Win rate by COMPONENT PRESENCE (which parts help)")

    min_n = max(15, int(0.01 * base["n"]))
    combos = best_combos(setups, min_n)
    combo_data = {k: v for k, v in combos}
    _bar(fig.add_subplot(gs[2, 1]), combo_data,
         f"Best 2-way FILTER COMBOS by expectancy (n>={min_n})")

    fig.suptitle("OTE-Signal-Bot — which filters actually have an edge? "
                 "(trend direction, trendline break & combinations)",
                 color="#fff", fontsize=13, fontweight="bold", y=0.985)
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    return {"base": base, "live": live, "tl_break": tl_break, "align": align,
            "parts": parts, "combos": combos,
            "by_dir": by(setups, FEATURES["dir"]),
            "by_sweep": by(setups, FEATURES["sweep"]),
            "by_pos": by(setups, FEATURES["sweeppos"]),
            "by_sess": by(setups, FEATURES["session"]),
            "by_order": by(setups, lambda s: s["order"])}


def _fmt_table(title, data):
    lines = [title]
    for k, v in sorted(data.items(), key=lambda kv: kv[1]["expR"], reverse=True):
        lines.append(f"  {k}: {v['win_rate']:.0f}% win, {v['expR']:+.2f}R "
                     f"({v['wins']}W/{v['losses']}L/{v['be']}BE, n={v['n']})")
    return lines


def _short_caption(stats_d, period):
    """Concise caption for the photo (Telegram caps photo captions at 1024)."""
    b, live = stats_d["base"], stats_d["live"]
    tl, al, dr = stats_d["tl_break"], stats_d["align"], stats_d["by_dir"]

    def pick(data, want):
        return data.get(want, {"win_rate": 0.0, "expR": 0.0, "n": 0})

    with_tl = pick(tl, "TL break")
    no_tl = pick(tl, "no TL")
    w_al = pick(al, "with HTF")
    a_al = pick(al, "against HTF")
    short = pick(dr, "short")
    long_ = pick(dr, "long")
    lines = [
        "OTE Signal Bot — filter comparison (why your filter is missing edge)",
        f"5m replayed at min-confluence 2 over {period}. R: WIN=+~2R, LOSS=-1R, BE=0R.",
        "Expectancy (R) is the real edge — not win rate.",
        "",
        f"Baseline {b['n']}: win {b['win_rate']:.1f}% | {b['expR']:+.2f}R",
        f"Live 3/3 (S+F+T) {live['n']}: win {live['win_rate']:.1f}% | {live['expR']:+.2f}R",
        "",
        f"Trendline break — WITH: {with_tl['win_rate']:.1f}% {with_tl['expR']:+.2f}R "
        f"(n={with_tl['n']})  vs  WITHOUT: {no_tl['win_rate']:.1f}% {no_tl['expR']:+.2f}R "
        f"(n={no_tl['n']})",
        f"Trend direction — short: {short['win_rate']:.1f}% {short['expR']:+.2f}R "
        f"(n={short['n']})  vs  long: {long_['win_rate']:.1f}% {long_['expR']:+.2f}R "
        f"(n={long_['n']})",
        f"HTF alignment — with: {w_al['win_rate']:.1f}% {w_al['expR']:+.2f}R "
        f"(n={w_al['n']})  vs  against: {a_al['win_rate']:.1f}% {a_al['expR']:+.2f}R "
        f"(n={a_al['n']})",
        "",
        "Top edges (by expectancy):",
    ]
    for k, v in stats_d["combos"][:4]:
        lines.append(f"  • {k}: {v['win_rate']:.0f}% win, {v['expR']:+.2f}R (n={v['n']})")
    lines += ["", "See the image; full tables follow in the next message.",
              "Research only — not financial advice."]
    return "\n".join(lines)[:1020]


def details(stats_d):
    """Full breakdown as plain text (sent as follow-up messages)."""
    lines = ["OTE Signal Bot — filter comparison, full breakdown", ""]
    lines += _fmt_table("Trend direction", stats_d["by_dir"])
    lines += [""] + _fmt_table("HTF-bias alignment", stats_d["align"])
    lines += [""] + _fmt_table("Trendline broken?", stats_d["tl_break"])
    lines += [""] + _fmt_table("Component presence", stats_d["parts"])
    lines += [""] + _fmt_table("Sweep side", stats_d["by_sweep"])
    lines += [""] + _fmt_table("Sweep vs inverse-FVG", stats_d["by_pos"])
    lines += [""] + _fmt_table("Session", stats_d["by_sess"])
    lines += [""] + _fmt_table("Component order", stats_d["by_order"])
    lines += ["", "Best 2-way filter combos by expectancy"]
    for k, v in stats_d["combos"]:
        lines.append(f"  {k}: {v['win_rate']:.0f}% win, {v['expR']:+.2f}R "
                     f"({v['wins']}W/{v['losses']}L, n={v['n']})")
    return "\n".join(lines)


def _chunks(text, size=3500):
    out, cur = [], ""
    for ln in text.split("\n"):
        if cur and len(cur) + len(ln) + 1 > size:
            out.append(cur)
            cur = ln
        else:
            cur = f"{cur}\n{ln}" if cur else ln
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--timeframes", default="5m")
    ap.add_argument("--period", default="30d")
    ap.add_argument("--min-confluence", type=int, default=2)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--out", default="filter_study.png")
    ap.add_argument("--telegram-token", default=None)
    ap.add_argument("--telegram-chat", default=None)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    tf = args.timeframes.split(",")[0].strip()
    htf, _ = TF_CONFIG.get(tf, ("15m", "60d"))
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"Replaying {len(symbols)} symbols on {tf} over {args.period} "
          f"(min_confluence={args.min_confluence})...", flush=True)
    setups = collect(symbols, tf, htf, args.period, args.min_confluence,
                     args.step, today)
    print(f"Collected {len(setups)} setups.", flush=True)
    if not setups:
        print("No setups collected.", flush=True)
        return

    stats_d = render(setups, args.out, args.period, tf, today)
    print(details(stats_d), flush=True)

    if args.telegram_token and args.telegram_chat:
        cap = _short_caption(stats_d, args.period)
        detail_chunks = _chunks(details(stats_d))
        for chat in [c.strip() for c in args.telegram_chat.split(",") if c.strip()]:
            _post_photo(args.out, cap, args.telegram_token, chat)
            for chunk in detail_chunks:
                send_telegram_text(args.telegram_token, chat, chunk)
            print(f"sent filter study to {chat}", flush=True)


if __name__ == "__main__":
    main()
