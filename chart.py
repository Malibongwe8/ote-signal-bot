"""
TradingView-style chart renderer for OTE+SMC signals.
Draws real candlesticks + Entry / SL / TP levels and saves a PNG.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from ote_strategy import sr_chart_data, SR_MIN_BARS


BG = "#131722"       # TradingView dark background
GRID = "#1e222d"     # faint grid
AXIS = "#2a2e39"     # axis lines
TEXT = "#d1d4dc"     # light text
UP = "#26a69a"       # bullish candle
DOWN = "#ef5350"     # bearish candle
ENTRY_C = "#2962ff"  # entry line
TP_C = "#26a69a"     # take profit
SL_C = "#ef5350"     # stop loss
IFVG_C = "#ff4d8d"   # inverse fair value gap zone (pink)
IFVG_T = "#ff9ec4"   # inverse FVG label
TL_C = "#ff9800"     # broken trendline (orange)
SWEEP_C = "#e91e63"  # liquidity sweep marker


def render_chart(df: pd.DataFrame, signal: dict, out_path: str, bars: int = 90):
    """df: OHLC dataframe (open/high/low/close). signal: dict with entry/stop/target."""
    d = df.iloc[-bars:].copy()
    n = len(d)
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=110)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # --- Candles ---
    for i, (idx, row) in enumerate(d.iterrows()):
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        color = UP if c >= o else DOWN
        # wick
        ax.plot([i, i], [l, h], color=color, linewidth=1.0, zorder=2)
        # body
        body_h = abs(c - o) or (h - l) * 0.001
        ax.add_patch(Rectangle((i - 0.35, min(o, c)), 0.7, body_h,
                               facecolor=color, edgecolor=color, zorder=3))

    entry, stop, target = signal["entry"], signal["stop"], signal["target"]
    tp1 = signal.get("tp1")
    is_long = signal["direction"] == "long"

    # --- Shaded risk / reward regions ---
    ax.axhspan(min(entry, target), max(entry, target), color=TP_C, alpha=0.08, zorder=1)
    ax.axhspan(min(entry, stop), max(entry, stop), color=SL_C, alpha=0.08, zorder=1)

    # --- Level lines (Entry, TP1, TP2, SL) ---
    ax.axhline(entry, color=ENTRY_C, lw=1.4, ls="--", zorder=4)
    ax.axhline(target, color=TP_C, lw=1.4, ls="-", zorder=4)              # TP2
    if tp1 is not None:
        ax.axhline(tp1, color=TP_C, lw=1.0, ls="-.", alpha=0.8, zorder=4)  # TP1
    ax.axhline(stop, color=SL_C, lw=1.4, ls="-", zorder=4)

    # --- Right-side labels ---
    x_lab = n - 0.5
    ax.text(x_lab, entry, f"  Entry {entry:.5g} (current price)", color=ENTRY_C,
            va="center", ha="left", fontsize=9, fontweight="bold")
    if signal.get("type") in ("EXIT", "TP1"):
        ex = signal.get("exit", entry)
        state = (signal.get("outcome") or ("TP1" if signal.get("type") == "TP1" else "")).upper()
        ex_color = UP if state in ("WIN", "TP1") else DOWN
        ax.axhline(ex, color=ex_color, lw=1.6, ls=":", zorder=5)
        ax.text(x_lab, ex, f"  Exit {ex:.5g} ({state})", color=ex_color,
                va="center", ha="left", fontsize=9, fontweight="bold")
    else:
        ax.text(x_lab, target, f"  TP2 {target:.5g}  ({signal.get('rr', 2)}R)",
                color=TP_C, va="center", ha="left", fontsize=9, fontweight="bold")
        if tp1 is not None:
            ax.text(x_lab, tp1, f"  TP1 {tp1:.5g}", color=TP_C, alpha=0.85,
                    va="center", ha="left", fontsize=8)
        ax.text(x_lab, stop, f"  SL {stop:.5g}", color=SL_C,
                va="center", ha="left", fontsize=9, fontweight="bold")

    # --- Swing high/low the OTE is acting on + the OTE zone ---
    SW = "#f5a623"          # swing marker colour
    sh_p = signal.get("swing_high")
    sl_p = signal.get("swing_low")
    zt = signal.get("ote_top")
    zb = signal.get("ote_bottom")
    if zt is not None and zb is not None:
        ax.axhspan(min(zt, zb), max(zt, zb), color="#2962ff", alpha=0.12, zorder=1)
        ax.text(1, (zt + zb) / 2, " OTE 0.62-0.79", color="#9aa0aa",
                fontsize=8, va="center", ha="left", zorder=6)
    if sh_p is not None:
        ax.axhline(sh_p, color=SW, lw=1.0, ls=":", alpha=0.9, zorder=3)
        ax.text(x_lab, sh_p, f"  Swing High {sh_p:.5g}", color=SW,
                va="center", ha="left", fontsize=8)
    if sl_p is not None:
        ax.axhline(sl_p, color=SW, lw=1.0, ls=":", alpha=0.9, zorder=3)
        ax.text(x_lab, sl_p, f"  Swing Low {sl_p:.5g}", color=SW,
                va="center", ha="left", fontsize=8)
    # Markers placed exactly on the swing bars (when in view)
    off_hi = signal.get("swing_high_offset")
    off_lo = signal.get("swing_low_offset")
    if sh_p is not None and isinstance(off_hi, int) and 0 <= off_hi <= n - 1:
        ax.scatter([(n - 1) - off_hi], [sh_p], marker="o", s=55,
                   facecolors="none", edgecolors=SW, linewidths=1.4, zorder=7)
    if sl_p is not None and isinstance(off_lo, int) and 0 <= off_lo <= n - 1:
        ax.scatter([(n - 1) - off_lo], [sl_p], marker="o", s=55,
                   facecolors="none", edgecolors=SW, linewidths=1.4, zorder=7)

    # --- Reversal model overlays: inverse FVG zone, broken trendline, sweep ---
    # Inverse FVG (flipped fair value gap): a shaded band extending to the right,
    # like the reference chart.
    it = signal.get("ifvg_top")
    ib = signal.get("ifvg_bottom")
    if it is not None and ib is not None and it != ib:
        x0 = max(0.0, (n - 1) - (signal.get("ifvg_offset") or 0))
        ax.add_patch(Rectangle((x0, min(it, ib)), max(1.0, n - x0), abs(it - ib),
                               facecolor=IFVG_C, edgecolor=IFVG_C, alpha=0.22,
                               zorder=1))
        ax.text(x0 + 0.4, (it + ib) / 2, " Inverse FVG", color=IFVG_T,
                fontsize=8, va="center", ha="left", zorder=6)

    # Broken trendline: the descending resistance (long) / ascending support
    # (short) line that the reversal broke.
    tl = signal.get("trendline")
    if tl:
        slope = tl["slope"]
        val_last = tl["value_at_last"]

        def _tv(off):
            return val_last - slope * off

        brk = int(tl.get("break_offset", 0))
        x_brk = (n - 1) - brk
        x0 = max(0, (n - 1) - int(tl.get("start_offset", n - 1)))
        ax.plot([x0, x_brk], [_tv((n - 1) - x0), _tv(brk)], color=TL_C, lw=1.6,
                zorder=5)
        xe = min(n - 1, x_brk + 8)          # short dotted projection past break
        ax.plot([x_brk, xe], [_tv(brk), _tv(brk - (xe - x_brk))], color=TL_C,
                lw=1.0, ls=":", alpha=0.7, zorder=5)
        if 0 <= x_brk <= n - 1:
            ax.scatter([x_brk], [_tv(brk)], marker="x", s=90, color=TL_C,
                       linewidths=2, zorder=7)
            ax.text(x_brk - 0.6, _tv(brk), "Trendline break  ", color=TL_C,
                    fontsize=8, va="bottom", ha="right", zorder=7)

    # Liquidity sweep marker (the extreme that was swept before the reversal).
    sp = signal.get("sweep_price")
    so = signal.get("sweep_offset")
    if sp is not None and isinstance(so, int) and 0 <= so <= n - 1:
        xs = (n - 1) - so
        ax.scatter([xs], [sp], marker="x", s=110, color=SWEEP_C,
                   linewidths=2.2, zorder=7)
        ax.text(xs, sp, "  Sweep", color=SWEEP_C, fontsize=8, va="top",
                ha="center", zorder=7)

    # --- Entry marker: sits on the entry price, which is the current price
    #     (the last candle's close), so entry and price line up exactly. ---
    ax.axvline(n - 1, color=ENTRY_C, lw=0.8, ls=":", alpha=0.6, zorder=1)
    marker = "^" if is_long else "v"
    mcolor = UP if is_long else DOWN
    ax.scatter([n - 1], [entry], marker=marker, s=160, color=mcolor, zorder=6)

    # --- Frame the view on the trade plan + the visible candles. The plan
    #     (Entry / SL / TP1 / TP2) always hugs the price action; far-off swing
    #     or OTE lines are drawn but never stretch the scale and push the plan
    #     away from the entry. ---
    lo = min(entry, stop, target)
    hi = max(entry, stop, target)
    if tp1 is not None:
        lo, hi = min(lo, tp1), max(hi, tp1)
    if it is not None and ib is not None:
        lo, hi = min(lo, it, ib), max(hi, it, ib)
    lo = min(lo, float(d["low"].min()))
    hi = max(hi, float(d["high"].max()))
    pad = (hi - lo) * 0.06 or 1e-9
    ax.set_ylim(lo - pad, hi + pad)

    # --- Styling to mimic TradingView ---
    ax.tick_params(colors=TEXT, labelsize=8)
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_xlim(-1, n + 6)

    direction = signal["direction"].upper()
    label = signal.get("label") or signal["symbol"]
    # List only the model parts that are actually present (and drawn).
    parts = []
    if signal.get("sweep_price") is not None:
        parts.append("Liquidity Sweep")
    if signal.get("ifvg_top") is not None:
        parts.append("Inverse FVG")
    if signal.get("trendline"):
        parts.append("Trendline Break")
    suffix = " + ".join(parts) if parts else "OTE+SMC setup"
    title = (f"{label}  •  {signal.get('timeframe','')}  •  {direction}"
             f"   |   {suffix}")
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)

    conf = "+".join(signal.get("confluence", []))
    kl = signal.get("key_level")
    tp1s = f"   TP1 {tp1:.5g}" if tp1 is not None else ""
    sub = f"Entry {entry:.5g}   SL {stop:.5g}{tp1s}   TP2 {target:.5g}" + \
          (f"   |   key level {kl:.5g}" if kl is not None else "") + \
          (f"   |   {conf}" if conf else "")
    ax.text(0.005, 0.985, sub, transform=ax.transAxes, color="#787b86",
            fontsize=8.5, ha="left", va="top")

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# Secondary chart: Support / Resistance map
# (`df` is already the S/R source timeframe supplied by the caller.)
# --------------------------------------------------------------------------- #
RES_C = "#ef5350"     # resistance = red
SUP_C = "#26a69a"     # support = green


def render_sr_chart(df: pd.DataFrame, signal: dict, out_path: str,
                    min_bars: int = SR_MIN_BARS, src_tf: str = None):
    """Secondary chart: candlesticks with support (green) / resistance (red)
    levels highlighted, showing at least `min_bars` candles, the last retest of
    a level *before* the signal annotated, and the trade plan (Entry/SL/TP1/TP2).
    `src_tf` is the timeframe the candles come from (at least 15m)."""
    d, levels, tol, retest = sr_chart_data(df, min_bars)
    n = len(d)
    current_price = float(d["close"].iloc[-1])

    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=110)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # --- Candles ---
    for i, (idx, row) in enumerate(d.iterrows()):
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        color = UP if c >= o else DOWN
        ax.plot([i, i], [l, h], color=color, linewidth=1.0, zorder=2)
        body_h = abs(c - o) or (h - l) * 0.001
        ax.add_patch(Rectangle((i - 0.35, min(o, c)), 0.7, body_h,
                               facecolor=color, edgecolor=color, zorder=3))

    # --- Support / resistance levels ---
    x_lab = n - 0.5
    for lv in levels:
        price = lv["price"]
        color = RES_C if lv["kind"] == "resistance" else SUP_C
        ax.axhspan(price - tol, price + tol, color=color, alpha=0.07, zorder=1)
        ax.axhline(price, color=color, lw=1.3, ls="--", alpha=0.9, zorder=4)
        tag = "R" if lv["kind"] == "resistance" else "S"
        ax.text(x_lab, price, f"  {tag} {price:.5g} ({lv['touches']})",
                color=color, va="center", ha="left", fontsize=8,
                fontweight="bold")

    # --- Trade plan: Entry / SL / TP1 / TP2 (same levels as the main chart) ---
    entry = signal.get("entry")
    stop = signal.get("stop")
    target = signal.get("target")
    tp1 = signal.get("tp1")
    if target is not None:
        ax.axhline(target, color=TP_C, lw=1.4, ls="-", zorder=5)          # TP2
        ax.text(x_lab, target, f"  TP2 {target:.5g}", color=TP_C,
                va="center", ha="left", fontsize=8, fontweight="bold")
    if tp1 is not None:
        ax.axhline(tp1, color=TP_C, lw=1.0, ls="-.", alpha=0.85, zorder=5)  # TP1
        ax.text(x_lab, tp1, f"  TP1 {tp1:.5g}", color=TP_C, alpha=0.85,
                va="center", ha="left", fontsize=8)
    if entry is not None:
        ax.axhline(entry, color=ENTRY_C, lw=1.4, ls="--", zorder=5)
        ax.text(x_lab, entry, f"  Entry {entry:.5g}", color=ENTRY_C,
                va="center", ha="left", fontsize=8, fontweight="bold")
    if stop is not None:
        ax.axhline(stop, color=SL_C, lw=1.4, ls="-", zorder=5)
        ax.text(x_lab, stop, f"  SL {stop:.5g}", color=SL_C,
                va="center", ha="left", fontsize=8, fontweight="bold")

    # --- Last retest before the signal ---
    if retest is not None:
        rj = retest["index"]
        color = RES_C if retest["kind"] == "resistance" else SUP_C
        bars_ago = (n - 1) - rj
        ax.scatter([rj], [retest["price"]], marker="o", s=170,
                   facecolors="none", edgecolors=color, linewidths=2.0, zorder=8)
        # Put the label on whichever side of the marker has more room.
        if rj > n * 0.5:
            tx, ha = max(1, rj - 25), "right"
        else:
            tx, ha = min(n - 2, rj + 25), "left"
        ax.annotate(
            f"Last retest before signal: {retest['kind'].upper()} "
            f"@ {retest['price']:.5g}\n({bars_ago} candle{'s' if bars_ago != 1 else ''} ago)",
            xy=(rj, retest["price"]), xytext=(tx, retest["price"]),
            color=color, fontsize=9, fontweight="bold",
            ha=ha, va="center", zorder=9,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.4))

    # --- Signal marker: on the entry (= the current price of the trade) so it
    #     lines up with the Entry line. ---
    direction = signal.get("direction", "")
    is_long = direction == "long"
    ax.axvline(n - 1, color=ENTRY_C, lw=0.8, ls=":", alpha=0.6, zorder=1)
    mark_price = entry if entry is not None else current_price
    ax.scatter([n - 1], [mark_price], marker="^" if is_long else "v", s=160,
               color=UP if is_long else DOWN, zorder=7)

    # --- Styling ---
    ax.tick_params(colors=TEXT, labelsize=8)
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_xlim(-1, n + 9)

    tf = signal.get("timeframe", "")
    src_tf = src_tf or tf
    symbol = signal.get("symbol", "")
    extra = f"   (for {tf} signal)" if src_tf != tf else ""
    ax.set_title(f"{symbol}  •  {src_tf}  •  {direction.upper()}   |   "
                 f"Support / Resistance map{extra}",
                 color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)
    sup_n = sum(1 for l in levels if l["kind"] == "support")
    res_n = len(levels) - sup_n
    retest_txt = (f"Last retest: {retest['kind'].upper()} @ {retest['price']:.5g}"
                  if retest else "Last retest: none found")
    plan = (f"Entry {entry:.5g}   SL {stop:.5g}"
            + (f"   TP1 {tp1:.5g}" if tp1 is not None else "")
            + (f"   TP2 {target:.5g}" if target is not None else "")
            if entry is not None and stop is not None else "")
    ax.text(0, 1.015,
            f"Green = support ({sup_n})   Red = resistance ({res_n})   |   "
            f"{retest_txt}   |   {n} candles"
            + (f"\n{plan}" if plan else ""),
            transform=ax.transAxes, color="#787b86", fontsize=9, ha="left")

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out_path
