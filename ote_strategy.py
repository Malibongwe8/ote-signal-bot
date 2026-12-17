"""
OTE (Optimal Trade Entry) + SMC (Smart Money Concepts) Strategy Engine
======================================================================
Implements the OTE framework from the slides:
  - Fibonacci OTE zone (0.62 / 0.705 / 0.79 retracement)
  - Higher-timeframe bias (Daily / H4)
  - PD Arrays: FVG (Fair Value Gap), Order Blocks, Liquidity Sweeps (SSL/BSL)
  - Killzone filtering (London 02-05 NY, NY 07-10 NY)
  - Lower-timeframe confirmation entry

DISCLAIMER: This is research / backtesting code. It is not financial advice.
Past backtested performance does not guarantee future results. Trading
involves substantial risk of loss.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class Swing:
    index: int
    price: float
    kind: str  # "high" or "low"


@dataclass
class FVG:
    index: int          # middle candle index of the 3-candle gap
    top: float
    bottom: float
    bullish: bool       # True = bullish FVG (gap up), False = bearish


@dataclass
class OrderBlock:
    index: int
    top: float
    bottom: float
    bullish: bool       # True = bullish OB (last down candle before up move)


@dataclass
class LiquiditySweep:
    index: int
    price: float
    kind: str           # "SSL" (sell-side, lows swept) or "BSL" (buy-side, highs swept)


@dataclass
class Trade:
    entry_index: int
    entry_price: float
    direction: str      # "long" or "short"
    stop: float
    target: float       # final target (TP2)
    risk_reward: float
    tp1: float = 0.0    # first scale-out target (1R)
    tp1_hit: bool = False
    pnl_pct: float = 0.0
    r_multiple: float = 0.0
    exit_index: Optional[int] = None
    exit_price: Optional[float] = None
    outcome: str = "open"
    confluence: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _fractal_swings(df: pd.DataFrame, lookback: int = 2) -> Tuple[List[Swing], List[Swing]]:
    """Detect swing highs and lows using a fractal window of `lookback` bars."""
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    swing_highs: List[Swing] = []
    swing_lows: List[Swing] = []

    for i in range(lookback, n - lookback):
        if highs[i] == max(highs[i - lookback:i + lookback + 1]):
            swing_highs.append(Swing(i, highs[i], "high"))
        if lows[i] == min(lows[i - lookback:i + lookback + 1]):
            swing_lows.append(Swing(i, lows[i], "low"))
    return swing_highs, swing_lows


def find_fvgs(df: pd.DataFrame) -> List[FVG]:
    """Fair Value Gaps: 3-candle imbalance where middle candle leaves a gap."""
    fvgs: List[FVG] = []
    h = df["high"].values
    l = df["low"].values
    for i in range(1, len(df) - 1):
        # Bullish FVG: low[i+1] > high[i-1]
        if l[i + 1] > h[i - 1]:
            fvgs.append(FVG(i, l[i + 1], h[i - 1], bullish=True))
        # Bearish FVG: high[i+1] < low[i-1]
        elif h[i + 1] < l[i - 1]:
            fvgs.append(FVG(i, l[i - 1], h[i + 1], bullish=False))
    return fvgs


def find_order_blocks(df: pd.DataFrame, threshold: float = 1.0) -> List[OrderBlock]:
    """
    Order block: the last candle of opposite color before an aggressive move
    whose body exceeds `threshold` times the ATR.
    """
    obs: List[OrderBlock] = []
    o = df["open"].values
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values

    atr = _atr(df, 14)
    for i in range(1, len(df)):
        body = abs(c[i] - o[i])
        move = body
        if atr[i] <= 0:
            continue
        if move < threshold * atr[i]:
            continue
        # Bullish move: OB is the last bearish candle before it
        if c[i] > o[i]:
            prev_bearish = c[i - 1] < o[i - 1]
            if prev_bearish:
                obs.append(OrderBlock(i - 1, h[i - 1], l[i - 1], bullish=True))
        # Bearish move: OB is the last bullish candle before it
        elif c[i] < o[i]:
            prev_bullish = c[i - 1] > o[i - 1]
            if prev_bullish:
                obs.append(OrderBlock(i - 1, h[i - 1], l[i - 1], bullish=False))
    return obs


def find_liquidity_sweeps(df: pd.DataFrame, swing_highs: List[Swing],
                          swing_lows: List[Swing]) -> List[LiquiditySweep]:
    """
    Liquidity sweep: price takes out a prior swing high/low then closes back
    inside the range (wick through the level).
      BSL = buy-side liquidity swept (high taken)
      SSL = sell-side liquidity swept (low taken)
    """
    sweeps: List[LiquiditySweep] = []
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    high_levels = [sw.price for sw in swing_highs]
    low_levels = [sw.price for sw in swing_lows]

    for i in range(1, len(df)):
        # BSL: wick above a prior swing high, close below it
        for lv in high_levels:
            if h[i] > lv and c[i] < lv:
                sweeps.append(LiquiditySweep(i, lv, "BSL"))
                break
        # SSL: wick below a prior swing low, close above it
        for lv in low_levels:
            if l[i] < lv and c[i] > lv:
                sweeps.append(LiquiditySweep(i, lv, "SSL"))
                break
    return sweeps


def candle_confirms(df: pd.DataFrame, i: int, direction: str) -> Optional[str]:
    """Strong candlestick confirmation at bar i or i-1 (only high-quality
    patterns): bullish/bearish engulfing, or a hammer/shooting-star pin bar."""
    if i < 2:
        return None
    o = df["open"].values
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    for j in (i, i - 1):
        oo, cc, hh, ll = o[j], c[j], h[j], l[j]
        op, cp = o[j - 1], c[j - 1]
        rng = hh - ll
        if rng <= 0:
            continue
        body = abs(cc - oo)
        upper = hh - max(oo, cc)
        lower = min(oo, cc) - ll
        bull = cc > oo
        # Engulfing
        if direction == "long" and bull and cp < op and cc >= op and oo <= cp and body > 0:
            return "Engulfing"
        if direction == "short" and (not bull) and cp > op and cc <= op and oo >= cp and body > 0:
            return "Engulfing"
        # Pin bar (hammer / shooting star): dominant rejection wick
        if direction == "long" and lower >= 2 * body and upper <= body:
            return "Pin"
        if direction == "short" and upper >= 2 * body and lower <= body:
            return "Pin"
    return None


def ict_confirms(df: pd.DataFrame, i: int, direction: str,
                 sweeps: List[LiquiditySweep], atr: np.ndarray) -> Optional[str]:
    """ICT second confirmation: a displacement candle (strong body in the trade
    direction) or a liquidity sweep at/just before the entry bar."""
    o = df["open"].values
    c = df["close"].values
    for j in range(max(1, i - 2), i + 1):
        if atr[j] <= 0:
            continue
        body = c[j] - o[j]
        if direction == "long" and body >= 1.0 * atr[j]:
            return "Displacement"
        if direction == "short" and -body >= 1.0 * atr[j]:
            return "Displacement"
    for s in sweeps:
        if abs(s.index - i) <= 2:
            if (direction == "long" and s.kind == "SSL") or \
               (direction == "short" and s.kind == "BSL"):
                return "Sweep"
    return None


def strong_confirmation(df: pd.DataFrame, i: int, direction: str,
                        sweeps: List[LiquiditySweep], atr: np.ndarray):
    """Require BOTH a strong candlestick pattern AND an ICT signal.
    Returns (candle_label, ict_label) or (None, ...) when not confirmed."""
    return candle_confirms(df, i, direction), ict_confirms(df, i, direction, sweeps, atr)


def _atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).rolling(period).mean().values
    atr = np.nan_to_num(atr, nan=np.mean(tr[1:]) if len(tr) > 1 else 1.0)
    return atr


# --------------------------------------------------------------------------- #
# Bias and killzones
# --------------------------------------------------------------------------- #
def htf_bias(df_htf: pd.DataFrame) -> str:
    """
    Higher-timeframe bias using structure break + EMA.
    Returns "bullish", "bearish", or "neutral".
    """
    if len(df_htf) < 50:
        return "neutral"
    ema20 = df_htf["close"].ewm(span=20).mean().values
    ema50 = df_htf["close"].ewm(span=50).mean().values
    # Structure: higher highs / higher lows = bullish
    swing_highs, swing_lows = _fractal_swings(df_htf, lookback=3)
    last_high = swing_highs[-1].price if swing_highs else df_htf["high"].iloc[-1]
    last_low = swing_lows[-1].price if swing_lows else df_htf["low"].iloc[-1]
    prev_high = swing_highs[-2].price if len(swing_highs) > 1 else last_high
    prev_low = swing_lows[-2].price if len(swing_lows) > 1 else last_low

    bullish_structure = last_high > prev_high and last_low > prev_low
    bearish_structure = last_high < prev_high and last_low < prev_low
    ema_bullish = ema20[-1] > ema50[-1] and df_htf["close"].iloc[-1] > ema20[-1]
    ema_bearish = ema20[-1] < ema50[-1] and df_htf["close"].iloc[-1] < ema20[-1]

    if (bullish_structure or ema_bullish) and not bearish_structure:
        return "bullish"
    if (bearish_structure or ema_bearish) and not bullish_structure:
        return "bearish"
    return "neutral"


def htf_bias_series(df_htf: pd.DataFrame, lookback: int = 3,
                    shift: int = 1) -> pd.Series:
    """
    Per-bar HTF bias with NO lookahead. A fractal swing is only 'known'
    `lookback` bars after it forms, and the series is shifted so a still-forming
    HTF candle is never used. Returns a Series indexed like df_htf.
    """
    n = len(df_htf)
    if n < 50:
        return pd.Series(["neutral"] * n, index=df_htf.index)
    import bisect
    close = df_htf["close"].values
    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    sh, sl = _fractal_swings(df_htf, lookback)
    hkeys = [s.index + lookback for s in sh]   # first bar where swing is known
    lkeys = [s.index + lookback for s in sl]
    out = []
    for i in range(n):
        nh = bisect.bisect_right(hkeys, i)
        nl = bisect.bisect_right(lkeys, i)
        ema_bull = ema20[i] > ema50[i] and close[i] > ema20[i]
        ema_bear = ema20[i] < ema50[i] and close[i] < ema20[i]
        sbull = sbear = False
        if nh >= 2 and nl >= 2:
            lh, ph = sh[nh - 1].price, sh[nh - 2].price
            ll, pl = sl[nl - 1].price, sl[nl - 2].price
            sbull = lh > ph and ll > pl
            sbear = lh < ph and ll < pl
        b = "neutral"
        if (sbull or ema_bull) and not sbear:
            b = "bullish"
        elif (sbear or ema_bear) and not sbull:
            b = "bearish"
        out.append(b)
    s = pd.Series(out, index=df_htf.index)
    if shift:
        s = s.shift(shift).fillna("neutral")
    return s


def ltf_structure_agrees(swing_highs, swing_lows, i: int, direction: str,
                         max_age: int = None) -> bool:
    """
    Multi-timeframe agreement: require the lower timeframe's OWN structure to be
    trending the same way as the higher-timeframe bias — higher highs AND higher
    lows for a long, lower highs AND lower lows for a short. Filters out setups
    that fight the immediate chart even when the HTF bias says otherwise.
    """
    rh = [s for s in swing_highs if s.index < i and (max_age is None or i - s.index <= max_age)]
    rl = [s for s in swing_lows if s.index < i and (max_age is None or i - s.index <= max_age)]
    if len(rh) < 2 or len(rl) < 2:
        return False
    if direction == "long":
        return rh[-1].price > rh[-2].price and rl[-1].price > rl[-2].price
    return rh[-1].price < rh[-2].price and rl[-1].price < rl[-2].price


def build_levels(direction: str, entry: float, atr: float, swing_low: float,
                 swing_high: float, rr_ratio: float = 2.0, buffer_atr: float = 0.35,
                 max_risk_atr: float = 3.5, risk_mult: float = 2.0):
    """
    Dynamic stop with two targets (shared by the scanner and the backtest).

      SL  : just beyond the OTE-leg swing (the invalidation level) plus a
            volatility-scaled buffer (buffer_atr * ATR) -> widens when the market
            is wild, tightens when it is calm. Capped at max_risk_atr * ATR.
      TP1 : 1R — scale out half the position, bank a win, de-risk the rest.
      TP2 : the opposing structural extreme of the leg, and never less than
            rr_ratio * R ("a little more" than the old fixed target).

    risk_mult widens both the stop and the targets: every distance (SL, TP1,
    TP2) is scaled by it, so SL and TP are each twice as far by default.

    Returns (stop, tp1, tp2, risk) or None if the geometry is invalid.
    """
    if atr <= 0:
        return None
    if direction == "long":
        stop = swing_low - buffer_atr * atr
        risk = min(entry - stop, max_risk_atr * atr) * risk_mult
        if risk <= 0:
            return None
        stop = entry - risk
        tp1 = entry + risk
        tp2 = max(swing_high, entry + rr_ratio * risk)
    else:
        stop = swing_high + buffer_atr * atr
        risk = min(stop - entry, max_risk_atr * atr) * risk_mult
        if risk <= 0:
            return None
        stop = entry + risk
        tp1 = entry - risk
        tp2 = min(swing_low, entry - rr_ratio * risk)
    return stop, tp1, tp2, risk


# --------------------------------------------------------------------------- #
# Reversal model: liquidity sweep -> inverse FVG -> break of trendline
# --------------------------------------------------------------------------- #
SWEEP_MAX_AGE = 25     # bars within which a liquidity sweep still counts
TL_MAX_AGE = 15        # bars within which the trendline break still counts
IFVG_MAX_AGE = 40      # bars within which the FVG flip is still valid


def fit_trendline(swings: List[Swing], i: int):
    """Fit a straight line through the last two swing points at/before bar i.
    Returns (slope, intercept, x1, x2) for the line y = slope*x + intercept, or
    None when fewer than two swings are available."""
    pts = [s for s in swings if s.index <= i]
    if len(pts) < 2:
        return None
    p1, p2 = pts[-2], pts[-1]
    dx = p2.index - p1.index
    if dx == 0:
        return None
    slope = (p2.price - p1.price) / dx
    intercept = p1.price - slope * p1.index
    return slope, intercept, p1.index, p2.index


def _line_at(line, x: float) -> float:
    """Value of a trendline (slope, intercept, ...) at bar x."""
    return line[0] * x + line[1]


def trendline_break(df: pd.DataFrame, swing_highs: List[Swing],
                    swing_lows: List[Swing], i: int, direction: str,
                    atr: Optional[np.ndarray] = None, buffer_atr: float = 0.15,
                    max_age: int = TL_MAX_AGE):
    """Break of the local trendline — the trigger of the reversal.

    Long : the DESCENDING line through the last two swing HIGHS (falling
           resistance) is broken when a candle closes above it.
    Short: the ASCENDING line through the last two swing LOWS (rising support)
           is broken when a candle closes below it.
    Returns {"from_index","to_index","slope","intercept","break_index","value"}
    or None."""
    swings = swing_highs if direction == "long" else swing_lows
    line = fit_trendline(swings, i)
    if line is None:
        return None
    slope, intercept, x1, x2 = line
    # The trend being reversed must run against the trade: resistance falling
    # for a long, support rising for a short.
    if direction == "long" and slope > 0:
        return None
    if direction == "short" and slope < 0:
        return None
    closes = df["close"].values
    buf = (buffer_atr * atr[i]) if (atr is not None and atr[i] > 0) else 0.0
    for j in range(max(x2 + 1, i - max_age), i + 1):
        lv = _line_at(line, j)
        if direction == "long" and closes[j] > lv + buf:
            return {"from_index": x1, "to_index": x2, "slope": slope,
                    "intercept": intercept, "break_index": j, "value": lv}
        if direction == "short" and closes[j] < lv - buf:
            return {"from_index": x1, "to_index": x2, "slope": slope,
                    "intercept": intercept, "break_index": j, "value": lv}
    return None


def inverse_fvg(df: pd.DataFrame, fvgs: List[FVG], i: int, direction: str,
                max_age: int = IFVG_MAX_AGE):
    """Inverse Fair Value Gap (IFVG): an FVG whose polarity has flipped.

    Long : a BEARISH FVG that price later closed back ABOVE (it is now support),
           then retested — price traded back into the zone.
    Short: a BULLISH FVG that price closed back BELOW (now resistance), retested.
    Returns {"top","bottom","index","flip_index","retest_index"} or None."""
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    want_bull = (direction == "short")     # short uses a flipped bullish FVG
    for f in reversed(fvgs):
        if f.bullish != want_bull or f.index >= i:
            continue
        top, bottom = max(f.top, f.bottom), min(f.top, f.bottom)
        flip = None
        for j in range(f.index + 1, i + 1):
            if direction == "long" and c[j] > top:
                flip = j
                break
            if direction == "short" and c[j] < bottom:
                flip = j
                break
        if flip is None or (i - flip) > max_age:
            continue
        retest = None
        for j in range(flip + 1, i + 1):
            if l[j] <= top and h[j] >= bottom:
                retest = j
        if retest is None:
            continue
        return {"top": top, "bottom": bottom, "index": f.index,
                "flip_index": flip, "retest_index": retest}
    return None


def recent_sweep(sweeps: List[LiquiditySweep], i: int, direction: str,
                 max_age: int = SWEEP_MAX_AGE) -> Optional[LiquiditySweep]:
    """Most recent liquidity sweep of the correct side within `max_age` bars.
    A long needs an SSL sweep (sell-side liquidity taken at the lows); a short
    needs a BSL sweep (buy-side liquidity taken at the highs)."""
    want = "SSL" if direction == "long" else "BSL"
    best = None
    for s in sweeps:
        if s.kind == want and s.index < i and (i - s.index) <= max_age:
            if best is None or s.index > best.index:
                best = s
    return best


def adx(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Average Directional Index (Wilder). Measures trend strength, not
    direction: < ~20 = ranging/choppy, > ~25 = trending. Returns an array
    aligned to df rows (zeros until `period` bars are available)."""
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    n = len(c)
    if n < period + 1:
        return np.zeros(n)
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    up = h - np.concatenate(([h[0]], h[:-1]))
    dn = np.concatenate(([l[0]], l[:-1])) - l
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = pd.Series(tr).rolling(period).mean().values
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100 * pd.Series(plus_dm).rolling(period).mean().values / atr
        minus_di = 100 * pd.Series(minus_dm).rolling(period).mean().values / atr
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    return np.nan_to_num(pd.Series(dx).rolling(period).mean().values, nan=0.0)


def in_killzone(dt) -> bool:
    """
    Killzones in New York time:
      London Killzone: 02:00 - 05:00 NY (07:00 - 10:00 UTC)
      NY Killzone:     07:00 - 10:00 NY (12:00 - 15:00 UTC)
    dt must be timezone-aware or we assume UTC.
    """
    try:
        utc = dt.tz_convert("UTC") if dt.tzinfo is not None else dt
        hour = utc.hour
        return (7 <= hour < 10) or (12 <= hour < 15)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# OTE logic
# --------------------------------------------------------------------------- #
def ote_zones(swing_low_price: float, swing_high_price: float,
              direction: str) -> Tuple[float, float, float]:
    """
    Return (fib_062, fib_0705, fib_079) for the given swing.
    For a long (bullish OTE), fib is drawn low->high, retracement measured
    from high down:  price = high - level * (high - low)
    For a short, drawn high->low, retracement measured from low up.
    """
    rng = swing_high_price - swing_low_price
    if direction == "long":
        return (swing_high_price - 0.62 * rng,
                swing_high_price - 0.705 * rng,
                swing_high_price - 0.79 * rng)
    else:
        return (swing_low_price + 0.62 * rng,
                swing_low_price + 0.705 * rng,
                swing_low_price + 0.79 * rng)


def price_in_ote(price: float, zones: Tuple[float, float, float],
                 direction: str) -> bool:
    """OTE zone spans 0.62 to 0.79."""
    lo, mid, hi = zones
    zone_low = min(lo, hi)
    zone_high = max(lo, hi)
    return zone_low <= price <= zone_high


# --------------------------------------------------------------------------- #
# Main strategy runner
# --------------------------------------------------------------------------- #
def run_strategy(df_ltf: pd.DataFrame, df_htf: pd.DataFrame,
                 rr_ratio: float = 2.0,
                 atr_mult_stop: float = 1.5,
                 min_confluence: int = 2,
                 strict: bool = False,
                 direction_mode: str = "retest") -> List[Trade]:
    """
    Run the OTE+SMC strategy.

    df_ltf : lower-timeframe data (e.g. M5 / H1) where entries are taken
    df_htf : higher-timeframe data (e.g. H4 / D1) for bias
    rr_ratio: reward-to-risk target multiple
    atr_mult_stop: stop loss distance in ATR units
    min_confluence: number of PD arrays required inside OTE to take the trade
    direction_mode: "retest" (default) sets direction from the last support /
                    resistance retest (support -> long, resistance -> short);
                    "bias" is the legacy rule (HTF bias + LTF structure).
    """
    trades: List[Trade] = []
    if len(df_ltf) < 60 or len(df_htf) < 60:
        return trades

    atr = _atr(df_ltf, 14)
    swing_highs, swing_lows = _fractal_swings(df_ltf, lookback=3)
    fvgs = find_fvgs(df_ltf)
    obs = find_order_blocks(df_ltf, threshold=1.0)
    sweeps = find_liquidity_sweeps(df_ltf, swing_highs, swing_lows)

    h = df_ltf["high"].values
    l = df_ltf["low"].values
    c = df_ltf["close"].values
    o = df_ltf["open"].values
    dates = df_ltf.index

    # Per-bar HTF bias aligned to LTF bars (no lookahead). Align timezones
    # first: Yahoo returns daily bars tz-naive and intraday bars tz-aware.
    bs = htf_bias_series(df_htf)
    b_idx, l_idx = bs.index, df_ltf.index
    if (b_idx.tz is None) != (l_idx.tz is None):
        if b_idx.tz is not None:
            b_idx = b_idx.tz_convert("UTC").tz_localize(None)
        if l_idx.tz is not None:
            l_idx = l_idx.tz_convert("UTC").tz_localize(None)
    bias_ltf = pd.Series(bs.values, index=b_idx).reindex(
        l_idx, method="ffill").fillna("neutral")

    # Build quick lookup maps for confluence at each bar
    fvg_by_idx = {f.index: f for f in fvgs}
    ob_by_idx = {ob.index: ob for ob in obs}
    sweep_by_idx = {s.index: s for s in sweeps}

    in_trade: Optional[Trade] = None

    for i in range(60, len(df_ltf)):
        # Manage open trade (TP1 = scale out half, TP2 = final target)
        if in_trade is not None:
            t = in_trade
            long = t.direction == "long"
            hit_stop = (l[i] <= t.stop) if long else (h[i] >= t.stop)
            hit_tp2 = (h[i] >= t.target) if long else (l[i] <= t.target)
            hit_tp1 = (h[i] >= t.tp1) if long else (l[i] <= t.tp1)
            if hit_stop:                      # conservative: stop wins ties
                t.exit_price = t.stop
                t.outcome = "be" if t.tp1_hit else "loss"
            elif hit_tp2:
                t.exit_price = t.target
                t.outcome = "win"
            elif hit_tp1 and not t.tp1_hit:
                t.tp1_hit = True              # bank half at 1R, let the rest run
            if t.outcome != "open":
                t.exit_index = i
                R = (t.entry_price - t.stop) if long else (t.stop - t.entry_price)
                tp2_r = abs(t.target - t.entry_price) / R if R > 0 else 0.0
                if t.outcome == "win":
                    t.r_multiple = 0.5 * 1.0 + 0.5 * tp2_r   # half @1R + half @TP2
                elif t.outcome == "be":
                    t.r_multiple = 0.0                       # +0.5 TP1, -0.5 SL
                else:
                    t.r_multiple = -1.0
                t.pnl_pct = t.r_multiple * (R / t.entry_price) * 100
                trades.append(t)
                in_trade = None
            continue

        # Only look for entries inside killzones
        if not in_killzone(dates[i]):
            continue

        # Determine direction
        if direction_mode == "retest":
            # Last retest of a support/resistance level decides the direction:
            # support -> long, resistance -> short. Overrides the HTF bias.
            # Uses only bars up to i (no lookahead), same 150-bar window as the
            # signal chart.
            win = df_ltf.iloc[max(0, i - (SR_MIN_BARS + 10)):i + 1]
            _, _lvl, _tol, retest = sr_chart_data(win)
            if retest:
                direction = "long" if retest["kind"] == "support" else "short"
            else:
                b = bias_ltf.iloc[i]
                direction = ("long" if b == "bullish"
                             else "short" if b == "bearish" else None)
                if direction is None:
                    continue
        else:
            # Legacy: direction from HTF bias (per-bar, no lookahead), gated by
            # LTF structure agreement so we stop buying into a falling chart.
            b = bias_ltf.iloc[i]
            direction = None
            if b == "bullish":
                direction = "long"
            elif b == "bearish":
                direction = "short"
            else:
                continue
            if not ltf_structure_agrees(swing_highs, swing_lows, i, direction):
                continue

        # Find the most recent completed swing to draw the fib
        if direction == "long":
            # need a recent swing low -> swing high leg
            recent_lows = [s for s in swing_lows if s.index < i]
            recent_highs = [s for s in swing_highs if s.index < i]
            if not recent_lows or not recent_highs:
                continue
            sw_low = recent_lows[-1]
            sw_high = recent_highs[-1]
            if sw_low.index >= sw_high.index or sw_high.price <= sw_low.price:
                continue
            zones = ote_zones(sw_low.price, sw_high.price, "long")
        else:
            recent_highs = [s for s in swing_highs if s.index < i]
            recent_lows = [s for s in swing_lows if s.index < i]
            if not recent_highs or not recent_lows:
                continue
            sw_high = recent_highs[-1]
            sw_low = recent_lows[-1]
            if sw_high.index >= sw_low.index or sw_high.price <= sw_low.price:
                continue
            # ote_zones expects (swing_low, swing_high); the swapped order
            # returned the long zone and made sells trigger near the low.
            zones = ote_zones(sw_low.price, sw_high.price, "short")

        # Current price must be inside OTE zone
        cur_price = c[i]
        if not price_in_ote(cur_price, zones, direction):
            continue

        # Count confluence (PD arrays inside the OTE zone + liquidity sweep)
        confluence: List[str] = []
        # FVG in zone
        for f in fvgs:
            if f.index < i and (f.bullish == (direction == "long")):
                fvg_mid = (f.top + f.bottom) / 2
                if price_in_ote(fvg_mid, zones, direction):
                    confluence.append("FVG")
                    break
        # Order block in zone
        for ob in obs:
            if ob.index < i and (ob.bullish == (direction == "long")):
                ob_mid = (ob.top + ob.bottom) / 2
                if price_in_ote(ob_mid, zones, direction):
                    confluence.append("OB")
                    break
        # Liquidity sweep
        for s in sweeps:
            if s.index < i:
                if (direction == "long" and s.kind == "SSL") or \
                   (direction == "short" and s.kind == "BSL"):
                    confluence.append(f"Sweep({s.kind})")
                    break

        if len(confluence) < min_confluence:
            continue

        # Strong confirmation: a candlestick pattern AND an ICT signal together.
        cand, ict = strong_confirmation(df_ltf, i, direction, sweeps, atr)
        if strict and not (cand and ict):
            continue
        if cand and ict:
            confluence = confluence + [f"Candle:{cand}", f"ICT:{ict}"]

        # Entry + dynamic stop + TP1/TP2 (shared builder)
        entry = cur_price
        lv = build_levels(direction, entry, atr[i], sw_low.price, sw_high.price, rr_ratio)
        if lv is None:
            continue
        stop, tp1, tp2, risk = lv

        in_trade = Trade(
            entry_index=i,
            entry_price=entry,
            direction=direction,
            stop=stop,
            target=tp2,
            tp1=tp1,
            risk_reward=rr_ratio,
            confluence=confluence,
        )

    # Close any still-open trade at last price (mark-to-market in R)
    if in_trade is not None:
        t = in_trade
        last = len(df_ltf) - 1
        R = (t.entry_price - t.stop) if t.direction == "long" else (t.stop - t.entry_price)
        if R > 0:
            mtm = ((c[last] - t.entry_price) if t.direction == "long"
                   else (t.entry_price - c[last])) / R
            t.r_multiple = (0.5 if t.tp1_hit else 0.0) + 0.5 * mtm
            t.pnl_pct = t.r_multiple * (R / t.entry_price) * 100
        t.exit_index = last
        t.exit_price = c[last]
        t.outcome = "open"
        trades.append(t)

    return trades


# --------------------------------------------------------------------------- #
# Support / resistance levels (shared by the signal logic and the chart)
# --------------------------------------------------------------------------- #
SR_MIN_BARS = 150     # the S/R map always shows at least this many candles
SR_CLUSTER_ATR = 0.6  # cluster swing points within this many ATR into one level
SR_MAX_LEVELS = 6     # strongest levels to keep (kept readable)


def _cluster_levels(prices: List[float], tol: float):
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
    A level above the current price is resistance; below is support.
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


def last_retest(df: pd.DataFrame, levels, signal_idx: int, tol: float):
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
    """Window + levels shared by the S/R chart, its caption and the signal logic
    so all describe exactly the same candles.
    Returns (window_df, levels, tol, retest)."""
    bars = max(min_bars, SR_MIN_BARS)
    d = df.iloc[-bars:].copy() if len(df) > bars else df.copy()
    current_price = float(d["close"].iloc[-1])
    levels, tol = detect_sr_levels(d, current_price)
    retest = last_retest(d, levels, len(d) - 1, tol)
    return d, levels, tol, retest
