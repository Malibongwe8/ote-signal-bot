"""
Today's signal report — annotated per-trade charts + why they win / lose.
=======================================================================

Replays the LIVE model (min-confluence 3) over TODAY's 5m bars, takes each
signal it would have sent, replays the live exit rules, and produces:

  1. a summary image contrasting WINNERS vs LOSERS across the model
     conditions (where the sweep sits vs the inverse FVG; the component order),
  2. a montage of annotated charts of today's WINNERS,
  3. a montage of annotated charts of today's LOSERS,

and sends all three to Telegram.

Why trades win / lose (the same rules the live bot uses):
  * WIN  -> after entry, price runs in the trade direction and reaches TP2 (2R).
  * BE   -> TP1 (1R) is hit first, the stop moves to breakeven, then price
            returns to entry -> a scratch (counted separately).
  * LOSS -> price reverses through the stop (the swept extreme / far edge of
            the inverse-FVG zone) BEFORE reaching the target: the liquidity
            sweep failed (wrong-side liquidity / continuation) or the inverse
            FVG did not hold as support/resistance.

DISCLAIMER: Research / education only. NOT financial advice. Replayed results
are hypothetical and exclude spread, slippage and fees.
"""
import argparse
import math
import os
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("ERROR: pip install yfinance", file=sys.stderr)
    sys.exit(1)

from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from signal_scanner import TF_CONFIG, _label, find_new_signal, _post_photo
from chart import render_chart

BG = (15, 20, 32)
FG = (223, 227, 234)
GREEN = (38, 166, 154)
RED = (239, 83, 80)
HEAD = (255, 255, 255)
WARN = (240, 180, 60)

# The instruments the user called out — always shown if they fired today.
MUST_LABELS = ["XAUUSD", "NZDUSD", "EURUSD"]

DEFAULT_SYMBOLS = [
    "BTC-USD", "ETH-USD", "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X",
    "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "EURJPY=X", "GBPJPY=X", "GC=F",
]


def _font(size):
    try:
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def _disp_label(symbol):
    """Friendly name: strip Yahoo FX suffix so EURUSD=X -> EURUSD."""
    return _label(symbol).replace("=X", "").replace("=F", "")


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
    """Replay the live exit rules from bar i+1. Returns (outcome, exit_index)."""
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


def collect(symbols, ltf, htf, period, min_confluence, step, today):
    setups = []
    for symbol in symbols:
        try:
            df_l, df_h = fetch(symbol, ltf, htf, period)
        except Exception as e:
            print(f"  (fetch failed {symbol}: {e})", file=sys.stderr)
            continue
        if len(df_l) < 65:
            print(f"  (no data {symbol}: {len(df_l)} bars)", flush=True)
            continue
        idxs = [i for i, ts in enumerate(df_l.index)
                if str(ts)[:10] == today and i >= 60][::step]
        found = 0
        seen = set()
        cands = []
        for i in idxs:
            sub = df_l.iloc[:i + 1]
            ts = sub.index[i]
            sub_h = df_h[df_h.index <= ts]
            if len(sub_h) < 5:
                continue
            try:
                sig = find_new_signal(sub, sub_h, symbol, ltf, 2.0, min_confluence)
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
            outcome, exit_i = simulate(df_l, i, sig)
            cands.append({
                "symbol": symbol, "label": _disp_label(symbol), "tf": ltf,
                "direction": sig["direction"], "time": str(sig["bar_time"])[11:16],
                "order": order_string(sweep_i, ifvg_i, tl_i),
                "sweep_pos": sweep_vs_fvg(sig),
                "sweep_kind": sig.get("sweep_kind"),
                "outcome": outcome, "exit_i": exit_i, "sig": sig, "df": df_l, "i": i,
            })
        # Live rule: only one open position per symbol at a time — drop any signal
        # that fires while the previous trade for that symbol is still open.
        last_exit = -1
        for s in cands:
            if s["i"] <= last_exit:
                continue
            setups.append(s)
            last_exit = s["exit_i"]
            found += 1
        print(f"  {symbol}: {len(idxs)} today bars, {found} setup(s)", flush=True)
    return setups


def outcome_share(rows, keyfn, values):
    d = defaultdict(lambda: {"win": 0, "loss": 0, "be": 0})
    for r in rows:
        k = keyfn(r)
        if k in values:
            d[k][r["outcome"]] = d[k].get(r["outcome"], 0) + 1
    return d


def _grouped(ax, counts, values, title, labels=None):
    labels = labels or values
    x = np.arange(len(values))
    w = 0.38
    wins = [counts[v]["win"] for v in values]
    losses = [counts[v]["loss"] for v in values]
    ax.bar(x - w / 2, wins, w, color="#26a69a", label="wins")
    ax.bar(x + w / 2, losses, w, color="#ef5350", label="losses")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#ddd", fontsize=9)
    ax.set_title(title, color="#fff", fontsize=11, fontweight="bold")
    ax.tick_params(colors="#bbb")
    for s in ax.spines.values():
        s.set_color("#2a2e39")
    ax.grid(True, axis="y", color="#1e222d", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(facecolor="#1b2233", edgecolor="#2a2e39", labelcolor="#ddd", fontsize=8)
    for xi, (wi, lo) in enumerate(zip(wins, losses)):
        ax.text(xi - w / 2, wi + 0.3, str(wi), color="#9fd8d0", ha="center", fontsize=8)
        ax.text(xi + w / 2, lo + 0.3, str(lo), color="#f2a6a4", ha="center", fontsize=8)


def render_summary(setups, out_path, today):
    wins = [s for s in setups if s["outcome"] == "win"]
    losses = [s for s in setups if s["outcome"] == "loss"]
    bes = [s for s in setups if s["outcome"] == "be"]
    opn = [s for s in setups if s["outcome"] == "open"]
    n = len(wins) + len(losses) + len(bes)
    wr = (len(wins) / n * 100) if n else 0.0

    fig = plt.figure(figsize=(15, 10.5), dpi=110)
    fig.patch.set_facecolor("#0f1420")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.32, wspace=0.22)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.axis("off")
    ax0.set_facecolor("#0f1420")
    per = defaultdict(lambda: {"win": 0, "loss": 0, "be": 0, "open": 0})
    for s in setups:
        per[s["label"]][s["outcome"]] += 1
    must_lines = []
    for lbl in MUST_LABELS:
        d = per.get(lbl, {"win": 0, "loss": 0, "be": 0, "open": 0})
        must_lines.append(f"     {lbl:7s}: {d['win']}W / {d['loss']}L / {d['be']}BE")
    txt = (
        f"TODAY'S SIGNALS ({today}) — WHY SOME WIN, OTHERS LOSE\n"
        f"5m model, live config (all 3 conditions required)\n\n"
        f"  Today: {n} closed  |  WIN {len(wins)}  LOSS {len(losses)}  BE {len(bes)}"
        f"  |  win rate {wr:.1f}%   (pending {len(opn)})\n\n"
        "  WIN  = price reaches TP2 (2R) after entry  ->  the sweep held and the\n"
        "         inverse-FVG acted as support (long) / resistance (short).\n"
        "  BE   = TP1 (1R) hit first, stop moved to breakeven, price returned to\n"
        "         entry  ->  a scratch, not a loss.\n"
        "  LOSS = price reversed through the stop (swept extreme / far edge of the\n"
        "         inverse FVG) BEFORE the target  ->  the liquidity sweep failed\n"
        "         (continuation / stop-run) or the inverse FVG did not hold.\n\n"
        "  Your named signals are counted here:\n" + "\n".join(must_lines) + "\n\n"
        "  The two charts below split today's WINNERS vs LOSERS by condition."
    )
    ax0.text(0.01, 0.99, txt, color="#dfe3ea", fontsize=11, va="top", ha="left",
             transform=ax0.transAxes, family="DejaVu Sans Mono")

    positions = ["below", "inside", "above"]
    c1 = outcome_share(setups, lambda s: s["sweep_pos"], positions)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.set_facecolor("#0f1420")
    _grouped(ax1, c1, positions,
             "Where the SWEEP sat vs the inverse FVG",
             ["sweep\nbelow IFVG", "sweep\ninside IFVG", "sweep\nabove IFVG"])

    orders = sorted({s["order"] for s in setups},
                    key=lambda o: sum(1 for s in setups if s["order"] == o),
                    reverse=True)[:6]
    c2 = outcome_share(setups, lambda s: s["order"], set(orders))
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_facecolor("#0f1420")
    _grouped(ax2, c2, orders, "Component ORDER (S=Sweep, F=inv-FVG, T=TLbreak)")

    fig.suptitle(f"OTE Signal Bot — Today's results explained ({today})",
                 color="#fff", fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(out_path, facecolor="#0f1420", bbox_inches="tight")
    plt.close(fig)
    return {"n": n, "wins": len(wins), "losses": len(losses), "be": len(bes),
            "pending": len(opn), "win_rate": wr, "per": dict(per)}


def chart_for(s, path):
    sig = dict(s["sig"])
    if s["outcome"] == "win":
        sig.update(type="EXIT", outcome="win", exit=sig["target"])
    elif s["outcome"] == "loss":
        sig.update(type="EXIT", outcome="loss", exit=sig["stop"])
    elif s["outcome"] == "be":
        sig.update(type="EXIT", outcome="be", exit=sig["entry"])
    else:  # still open — mark to the latest close
        sig.update(type="EXIT", outcome="be",
                   exit=float(s["df"]["close"].values[s["exit_i"]]))
    df = s["df"].iloc[:s["i"] + 1]
    render_chart(df, sig, path, bars=90)
    return path


def pick(pool, n):
    chosen, used = [], set()
    for m in MUST_LABELS:
        for s in pool:
            if s["label"] == m and m not in used:
                chosen.append(s)
                used.add(m)
                break
    for s in pool:
        if len(chosen) >= n:
            break
        if s["label"] in used:
            continue
        chosen.append(s)
        used.add(s["label"])
    for s in pool:
        if len(chosen) >= n:
            break
        if s not in chosen:
            chosen.append(s)
    return chosen[:n]


def montage(items, cols, out_path, title, subtitle):
    if not items:
        return None
    tmp = tempfile.mkdtemp(prefix="rep_")
    tiles = []
    for k, s in enumerate(items):
        p = os.path.join(tmp, f"c{k}.png")
        try:
            chart_for(s, p)
            tiles.append((Image.open(p).convert("RGB"), s))
        except Exception as e:
            print(f"  (chart failed {s['label']}: {e})", file=sys.stderr)
    if not tiles:
        return None
    tw = 900
    scaled = []
    for im, s in tiles:
        h = int(im.height * tw / im.width)
        scaled.append((im.resize((tw, h)), s))
    th = max(im.height for im, _ in scaled)
    pad = 14
    cap_h = 34
    rows = math.ceil(len(scaled) / cols)
    title_h = 74
    W = cols * tw + (cols + 1) * pad
    H = title_h + rows * (th + cap_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((pad, 14), title, font=_font(30), fill=HEAD)
    d.text((pad, 50), subtitle, font=_font(18), fill=FG)
    for k, (im, s) in enumerate(scaled):
        r, c = divmod(k, cols)
        x = pad + c * (tw + pad)
        y = title_h + pad + r * (th + cap_h + pad)
        canvas.paste(im, (x, y))
        ocol = {"win": GREEN, "loss": RED, "be": WARN}[s["outcome"]]
        lab = (f"{s['label']} {s['tf']} {s['direction'].upper()} @ {s['time']}  |  "
               f"order {s['order']}  |  sweep {s['sweep_pos'] or '-'} IFVG  |  "
               f"{s['outcome'].upper()}")
        d.text((x + 2, y + th + 8), lab, font=_font(19), fill=ocol)
    canvas.save(out_path)
    return out_path


def caption(stats, today):
    lines = [
        "<b>OTE Signal Bot — Today's results explained</b>",
        f"{today} · 5m · live config (all 3 conditions required)",
        "",
        f"WIN <b>{stats['wins']}</b> · LOSS <b>{stats['losses']}</b> · "
        f"BE <b>{stats['be']}</b> → win rate <b>{stats['win_rate']:.1f}%</b>"
        f"  (pending {stats.get('pending', 0)})",
        "",
        "<b>Why</b> (same rules the bot uses):",
        "• WIN = price reaches TP2 (2R) → the sweep held and the inverse FVG acted as support/resistance.",
        "• BE = TP1 (1R) hit first, stop moved to breakeven, price came back → a scratch.",
        "• LOSS = price reversed through the stop (swept extreme / far edge of the inverse FVG) before the target → the sweep failed or the inverse FVG did not hold.",
        "",
        "Your named signals are counted:",
    ]
    for lbl in MUST_LABELS:
        d = stats["per"].get(lbl, {"win": 0, "loss": 0, "be": 0, "open": 0})
        lines.append(f"  {lbl}: {d['win']}W / {d['loss']}L / {d['be']}BE")
    lines += ["", "Images: 1) condition breakdown  2) today's WINNERS  3) today's LOSERS",
              "<i>Research only — not financial advice.</i>"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--timeframes", default="5m")
    ap.add_argument("--period", default="3d")
    ap.add_argument("--min-confluence", type=int, default=3)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--n", type=int, default=6, help="charts per montage")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--telegram-token", default=None)
    ap.add_argument("--telegram-chat", default=None)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    tf = args.timeframes.split(",")[0].strip()
    htf, _ = TF_CONFIG.get(tf, ("15m", "60d"))
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print(f"Replaying {len(symbols)} symbols on {tf} for {today} "
          f"(min_confluence={args.min_confluence})...", flush=True)
    setups = collect(symbols, tf, htf, args.period, args.min_confluence,
                     args.step, today)
    print(f"Today's setups: {len(setups)}", flush=True)
    if not setups:
        print("No setups today.", flush=True)
        return

    summary_png = os.path.join(args.outdir, "today_summary.png")
    stats = render_summary(setups, summary_png, today)

    wins = [s for s in setups if s["outcome"] == "win"]
    losses = [s for s in setups if s["outcome"] == "loss"]
    win_png = montage(pick(wins, args.n), 2,
                      os.path.join(args.outdir, "today_winners.png"),
                      f"TODAY'S WINNERS — {today}",
                      "price reached TP2 (2R): sweep held, inverse FVG acted as support/resistance")
    loss_png = montage(pick(losses, args.n), 2,
                       os.path.join(args.outdir, "today_losers.png"),
                       f"TODAY'S LOSERS — {today}",
                       "price reversed through the stop before target: sweep failed / inverse FVG did not hold")
    print(f"summary {stats}", flush=True)
    print(caption(stats, today).replace("<b>", "").replace("</b>", "")
          .replace("<i>", "").replace("</i>", ""), flush=True)

    if args.telegram_token and args.telegram_chat:
        cap = caption(stats, today)
        chats = [c.strip() for c in args.telegram_chat.split(",") if c.strip()]
        for chat in chats:
            for png in (summary_png, win_png, loss_png):
                if png:
                    _post_photo(png, cap if png == summary_png else "", args.telegram_token, chat)
            print(f"sent today's report to {chat}", flush=True)


if __name__ == "__main__":
    main()
