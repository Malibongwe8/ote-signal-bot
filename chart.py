"""
TradingView-style chart renderer for OTE+SMC signals.
Draws real candlesticks + Entry / SL / TP levels and saves a PNG.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from ote_strategy import _atr, _fractal_swings


BG = "#131722"       # TradingView dark background
GRID = "#1e222d"     # faint grid
AXIS = "#2a2e39"     # axis lines
TEXT = "#d1d4dc"     # light text
UP = "#26a69a"       # bullish candle
DOWN = "#ef5350"     # bearish candle
ENTRY_C = "#2962ff"  # entry line
TP_C = "#26a69a"     # take profit
SL_C = "#ef5350"     # stop loss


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
    ax.text(x_lab, entry, f"  Entry {entry:.5g}", color=ENTRY_C,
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

    # --- Entry marker ---
    ax.axvline(n - 1, color=ENTRY_C, lw=0.8, ls=":", alpha=0.6, zorder=1)
    marker = "^" if is_long else "v"
    mcolor = UP if is_long else DOWN
    ymark = min(stop, entry) if is_long else max(stop, entry)
    ax.scatter([n - 1], [ymark], marker=marker, s=160, color=mcolor, zorder=5)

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
    title = (f"{signal['symbol']}  •  {signal.get('timeframe','')}  •  {direction}"
             f"   |   OTE+SMC setup")
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)

    conf = "+".join(signal.get("confluence", []))
    tp1s = f"   TP1 {tp1:.5g}" if tp1 is not None else ""
    sub = f"Entry {entry:.5g}   SL {stop:.5g}{tp1s}   TP2 {target:.5g}" + \
          (f"   |   {conf}" if conf else "")
    ax.text(0, 1.015, sub, transform=ax.transAxes, color="#787b86",
            fontsize=9, ha="left")

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# Secondary chart: Support / Resistance map (15m only)
# --------------------------------------------------------------------------- #
RES_C = "#ef5350"     # resistance = red
SUP_C = "#26a69a"     # support = green
SR_MIN_BARS = 150     # always show at least this many candles
SR_CLUSTER_ATR = 0.6  # cluster swing points within this many ATR into one level
SR_MAX_LEVELS = 6     # strongest levels to plot (kept readable)


def _cluster_levels(prices, tol):
    """Group sorted prices that sit within `tol` of each other into one level."""
    if not prices:
        return []
    prices = sorted(prices)
    clusters = [[prices[0]]]
    for p in prices[1:]:
        if p - clusters[-1][-1] <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [(sum(c) / len(c), len(c)) for c in clusters]


def detect_sr_levels(df: pd.DataFrame, current_price: float, lookback: int = 3,
                     cluster_atr: float = SR_CLUSTER_ATR,
                     max_levels: int = SR_MAX_LEVELS):
    """Find support / resistance levels from fractal swings.

    Swing points that cluster together within `cluster_atr * ATR` become one
    level; `touches` counts how many swings formed it (a proxy for strength).
    A level above the current price is resistance (red); below is support (green).
    Returns (levels, tol) where tol is the cluster/touch tolerance in price.
    """
    swing_highs, swing_lows = _fractal_swings(df, lookback=lookback)
    atr_val = float(_atr(df, 14)[-1])
    if not atr_val or atr_val <= 0:
        atr_val = (float(df["high"].max()) - float(df["low"].min())) * 0.01 or 1.0
    tol = cluster_atr * atr_val

    points = [s.price for s in swing_highs] + [s.price for s in swing_lows]
    clustered = _cluster_levels(points, tol)
    levels = [{"price": round(price, 5),
               "kind": "resistance" if price > current_price else "support",
               "touches": count}
              for price, count in clustered]
    # Strongest (most touches) first, then closest to price, to stay uncluttered.
    levels.sort(key=lambda l: (-l["touches"], abs(l["price"] - current_price)))
    return levels[:max_levels], tol


def _last_retest(df: pd.DataFrame, levels, signal_idx: int, tol: float):
    """Most recent bar before the signal whose range touched a level.
    Returns {"index", "price", "kind"} or None."""
    h = df["high"].values
    l = df["low"].values
    for j in range(signal_idx - 1, -1, -1):
        for lv in levels:
            if (l[j] - tol) <= lv["price"] <= (h[j] + tol):
                return {"index": j, "price": lv["price"], "kind": lv["kind"]}
    return None


def sr_chart_data(df: pd.DataFrame, min_bars: int = SR_MIN_BARS):
    """Prepare the shared window + levels for the S/R chart and its caption so
    both describe exactly the same candles. Returns (window_df, levels, tol,
    retest)."""
    bars = max(min_bars, SR_MIN_BARS)
    d = df.iloc[-bars:].copy() if len(df) > bars else df.copy()
    current_price = float(d["close"].iloc[-1])
    levels, tol = detect_sr_levels(d, current_price)
    retest = _last_retest(d, levels, len(d) - 1, tol)
    return d, levels, tol, retest


def render_sr_chart(df: pd.DataFrame, signal: dict, out_path: str,
                    min_bars: int = SR_MIN_BARS):
    """Secondary chart: candlesticks with support (green) / resistance (red)
    levels highlighted, showing at least `min_bars` candles, and the last retest
    of a level *before* the signal annotated on the chart."""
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

    # --- Signal marker (entry bar = last candle) ---
    direction = signal.get("direction", "")
    is_long = direction == "long"
    ax.axvline(n - 1, color=ENTRY_C, lw=0.8, ls=":", alpha=0.6, zorder=1)
    ax.scatter([n - 1], [current_price], marker="^" if is_long else "v", s=160,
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
    symbol = signal.get("symbol", "")
    ax.set_title(f"{symbol}  •  {tf}  •  {direction.upper()}   |   "
                 f"Support / Resistance map",
                 color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)
    sup_n = sum(1 for l in levels if l["kind"] == "support")
    res_n = len(levels) - sup_n
    retest_txt = (f"Last retest: {retest['kind'].upper()} @ {retest['price']:.5g}"
                  if retest else "Last retest: none found")
    ax.text(0, 1.015,
            f"Green = support ({sup_n})   Red = resistance ({res_n})   |   "
            f"{retest_txt}   |   {n} candles",
            transform=ax.transAxes, color="#787b86", fontsize=9, ha="left")

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out_path
