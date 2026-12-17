"""
Reversal-model sequence analysis (sweep -> inverse FVG -> trendline break).
=========================================================================

Replays the live model bar-by-bar over recent data, records every setup it
finds together with the geometry/ordering of its three components, simulates
the LIVE exit rules (TP1 -> stop to breakeven, TP2 = win, stop = loss), and
reports win rate broken down by:

  * is the trendline actually broken? (trendline present vs absent)
  * is the liquidity sweep BELOW or ABOVE the inverse FVG zone?
  * in what ORDER do the three components occur, and which order wins most?

It renders one explanation image and (if a Telegram token/chat are given)
sends it to Telegram.

DISCLAIMER: Research / education only. NOT financial advice. Simulated /
replayed results are hypothetical and exclude spread, slippage and fees.
"""
import argparse
import os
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

from ote_strategy import in_killzone
from signal_scanner import (TF_CONFIG, _is_crypto, _label, find_new_signal,
                            _post_photo)

# Component tokens: S = liquidity Sweep, F = inverse FVG retest,
#                   T = Trendline break. The string is their time order.
TOK_FULL = {"S": "Sweep", "F": "inv-FVG", "T": "TLbreak"}

DEFAULT_SYMBOLS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD", "ADA-USD",
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "^GSPC", "^GDAXI",
]

MIN_BARS = 60
WINDOW = 400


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
    """Replay the live exit rules from bar i+1 onward."""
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
            return "be" if tp1_hit else "loss"
        if (hi >= tp2) if long else (lo <= tp2):
            return "win"
        if tp1 is not None and not tp1_hit and ((hi >= tp1) if long else (lo <= tp1)):
            tp1_hit = True
            stop = sig["entry"]
    return "open"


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
    """Where the swept extreme sits relative to the inverse-FVG band."""
    sp = sig.get("sweep_price")
    top, bot = sig.get("ifvg_top"), sig.get("ifvg_bottom")
    if sp is None or top is None:
        return None
    if sig["direction"] == "long":
        return "below" if sp < bot else ("inside" if sp <= top else "above")
    return "above" if sp > top else ("inside" if sp >= bot else "below")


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
            so = sig.get("sweep_offset")
            fo = sig.get("ifvg_offset")
            rfo = sig.get("ifvg_retest_offset")
            tl = sig.get("trendline")
            sweep_i = (i - so) if so is not None else None
            ifvg_origin = (i - fo) if fo is not None else None   # absolute FVG bar
            ifvg_i = (i - rfo) if rfo is not None else None       # retest bar
            tl_i = (i - tl["break_offset"]) if tl else None
            # De-duplicate by the absolute component bars so the same setup is
            # only counted once (the model keeps re-firing on later candles).
            key = (symbol, sig["direction"], sweep_i, ifvg_origin, tl_i)
            if key in seen:
                continue
            seen.add(key)
            outcome = simulate(df_l, i, sig)
            setups.append({
                "symbol": symbol, "label": _label(symbol), "direction": sig["direction"],
                "bar_time": str(sig["bar_time"]), "date": str(sig["bar_time"])[:10],
                "today": str(sig["bar_time"])[:10] == today,
                "sweep": sweep_i is not None, "ifvg": ifvg_i is not None,
                "tl": tl is not None,
                "sweep_kind": sig.get("sweep_kind"),
                "sweep_vs_fvg": sweep_vs_fvg(sig),
                "order": order_string(sweep_i, ifvg_i, tl_i),
                "outcome": outcome,
            })
        print(f"  {symbol}: {n} bars scanned", flush=True)
    return setups


def rate(rows):
    closed = [r for r in rows if r["outcome"] in ("win", "loss", "be")]
    wins = sum(1 for r in closed if r["outcome"] == "win")
    losses = sum(1 for r in closed if r["outcome"] == "loss")
    be = sum(1 for r in closed if r["outcome"] == "be")
    n = len(closed)
    return {"n": n, "wins": wins, "losses": losses, "be": be,
            "win_rate": (wins / n * 100) if n else 0.0}


def group_rate(setups, keyfn, min_n=1):
    groups = {}
    for s in setups:
        k = keyfn(s)
        if k is None:
            continue
        groups.setdefault(k, []).append(s)
    out = {}
    for k, rows in groups.items():
        r = rate(rows)
        r["open"] = sum(1 for x in rows if x["outcome"] == "open")
        if r["n"] >= min_n:
            out[k] = r
    return out


def _bar_panel(ax, data, title, color_win="#26a69a"):
    keys = list(data.keys())
    if not keys:
        ax.text(0.5, 0.5, "no closed samples", ha="center", va="center",
                color="#888", transform=ax.transAxes)
        ax.set_title(title, color="#eee", fontsize=11, fontweight="bold")
        ax.axis("off")
        return
    keys.sort(key=lambda k: data[k]["win_rate"], reverse=True)
    rates = [data[k]["win_rate"] for k in keys]
    labels = [f"{k}\n(n={data[k]['n']}, L={data[k]['losses']})" for k in keys]
    y = np.arange(len(keys))
    ax.barh(y, rates, color=color_win, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color="#ddd", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("win rate %", color="#ddd", fontsize=9)
    ax.tick_params(colors="#bbb", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#2a2e39")
    ax.grid(True, axis="x", color="#1e222d", alpha=0.6)
    ax.set_axisbelow(True)
    for yi, r in zip(y, rates):
        ax.text(r + 1, yi, f"{r:.0f}%", color="#eee", va="center", fontsize=8)
    ax.set_title(title, color="#eee", fontsize=11, fontweight="bold")


def render(setups, out_path, ltf, period, today):
    BG = "#0f1420"
    fig = plt.figure(figsize=(15, 11), dpi=110)
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.05, 1.05], hspace=0.45,
                          wspace=0.28)

    overall = rate(setups)
    today_rows = [s for s in setups if s["today"]]
    today_r = rate(today_rows)

    # --- Panel 1: explanation ---
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axis("off")
    ax0.set_facecolor(BG)
    txt = (
        "REVERSAL MODEL — SEQUENCE & WIN-RATE STUDY\n"
        f"5m model replayed over the last {period} of data (ltf={ltf}, killzones on)\n\n"
        "The model fires when 3 conditions line up:\n"
        "   S  Liquidity sweep      — price takes a prior swing low (SSL) or high (BSL)\n"
        "   F  Inverse FVG (IFVG)   — a fair-value gap flips polarity, then is retested\n"
        "   T  Trendline break      — the counter-trend line is broken by a close\n\n"
        "Exit rules (same as live): TP1 hit -> stop moves to breakeven; TP2 -> WIN; "
        "stop -> LOSS\n"
        f"Sample: {overall['n']} closed setups "
        f"(W {overall['wins']} / L {overall['losses']} / BE {overall['be']}), "
        f"overall win rate {overall['win_rate']:.1f}%\n"
        f"Today ({today}): {today_r['n']} closed "
        f"(W {today_r['wins']} / L {today_r['losses']} / BE {today_r['be']}), "
        f"win rate {today_r['win_rate']:.1f}%\n\n"
        "Order = the time order of S, F, T (e.g. 'SFT' = sweep, then IFVG retest, "
        "then trendline break)."
    )
    ax0.text(0.01, 0.98, txt, color="#dfe3ea", fontsize=10.5, va="top",
             ha="left", transform=ax0.transAxes, family="DejaVu Sans Mono")

    # --- Panel 2: order ---
    ax1 = fig.add_subplot(gs[1, 0])
    order_all = group_rate(setups, lambda s: s["order"], min_n=1)
    _bar_panel(ax1, order_all, "Win rate by component ORDER (S/F/T)")

    # --- Panel 3: sweep vs fvg ---
    ax2 = fig.add_subplot(gs[1, 1])
    pos = group_rate(setups, lambda s: s["sweep_vs_fvg"], min_n=1)
    pos = {("sweep " + k): v for k, v in pos.items()}
    _bar_panel(ax2, pos, "Win rate by sweep position vs inverse-FVG")

    # --- Panel 4: trendline present vs absent ---
    ax3 = fig.add_subplot(gs[2, 0])
    tl = group_rate(setups, lambda s: "TL broken" if s["tl"] else "no TL break",
                    min_n=1)
    _bar_panel(ax3, tl, "Win rate: trendline broken vs not")

    # --- Panel 5: live config (all three present) + direction ---
    ax4 = fig.add_subplot(gs[2, 1])
    allthree = [s for s in setups if s["sweep"] and s["ifvg"] and s["tl"]]
    d = group_rate(allthree, lambda s: "live 3/3 " + s["direction"].upper(), min_n=1)
    d["live 3/3 ALL"] = rate(allthree)
    _bar_panel(ax4, d, "Live config (all 3 present) — win rate")

    fig.suptitle("OTE-Signal-Bot — stuck-trade analysis: does the trendline break, "
                 "where is the sweep, which sequence wins?", color="#fff",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return {k: v for k, v in {
        "overall": overall, "today": today_r, "by_order": order_all,
        "by_sweep_pos": pos, "by_tl": tl, "live": d,
    }.items()}


def caption(stats, period, ltf, today):
    o = stats["overall"]
    t = stats["today"]
    lines = [
        "<b>OTE Signal Bot — sequence &amp; win-rate study</b>",
        f"5m model replayed over the last {period} (killzones on).",
        "",
        f"Overall: {o['n']} closed | win rate <b>{o['win_rate']:.1f}%</b> "
        f"(W {o['wins']} / L {o['losses']} / BE {o['be']})",
        f"Today {today}: {t['n']} closed | win rate {t['win_rate']:.1f}% "
        f"(W {t['wins']} / L {t['losses']} / BE {t['be']})",
        "",
        "<b>Order (S=Sweep, F=inv-FVG retest, T=Trendline break)</b>",
    ]
    for k, v in sorted(stats["by_order"].items(),
                       key=lambda kv: kv[1]["win_rate"], reverse=True):
        lines.append(f"  {k}: {v['win_rate']:.0f}% ({v['wins']}W/{v['losses']}L, n={v['n']})")
    lines.append("<b>Sweep position vs inverse-FVG</b>")
    for k, v in sorted(stats["by_sweep_pos"].items(),
                       key=lambda kv: kv[1]["win_rate"], reverse=True):
        lines.append(f"  {k}: {v['win_rate']:.0f}% (n={v['n']})")
    lines.append("<b>Trendline broken?</b>")
    for k, v in sorted(stats["by_tl"].items(),
                       key=lambda kv: kv[1]["win_rate"], reverse=True):
        lines.append(f"  {k}: {v['win_rate']:.0f}% (n={v['n']})")
    lines += ["", "See the attached chart for the full breakdown.",
              "<i>Research only — not financial advice.</i>"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--timeframes", default="5m")
    ap.add_argument("--period", default="5d")
    ap.add_argument("--min-confluence", type=int, default=2)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out", default="sequence_analysis.png")
    ap.add_argument("--telegram-token", default=None)
    ap.add_argument("--telegram-chat", default=None)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    tf = args.timeframes.split(",")[0].strip()
    htf, _ = TF_CONFIG.get(tf, ("15m", "60d"))
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"Analyzing {len(symbols)} symbols on {tf} over {args.period} "
          f"(min_confluence={args.min_confluence})...", flush=True)
    setups = collect(symbols, tf, htf, args.period, args.min_confluence,
                     args.step, today)
    print(f"Collected {len(setups)} setups.", flush=True)
    stats = render(setups, args.out, tf, args.period, today)
    print(caption(stats, args.period, tf, today).replace("<b>", "")
          .replace("</b>", "").replace("<i>", "").replace("</i>", "")
          .replace("&amp;", "&"), flush=True)

    if args.telegram_token and args.telegram_chat:
        cap = caption(stats, args.period, tf, today)
        for chat in [c.strip() for c in args.telegram_chat.split(",") if c.strip()]:
            _post_photo(args.out, cap, args.telegram_token, chat)
            print(f"sent analysis to {chat}", flush=True)


if __name__ == "__main__":
    main()
