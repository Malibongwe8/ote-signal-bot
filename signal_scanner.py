"""
Live 5m signal scanner for the reversal model.
==============================================
Scans crypto (24/7) plus FX, gold and indices (in killzones) on the 5m
timeframe, running the reversal model on each and emitting ENTRY / EXIT signals:

    liquidity sweep -> inverse fair value gap -> break of trendline -> target key levels

Delivery:
  - console + signals_log.jsonl (always)
  - Telegram via Bot API if --telegram-token and --telegram-chat are supplied
    (chart image + entry/SL/TP + a step-by-step analysis caption)
  - generic JSON webhook via --webhook

DISCLAIMER: Research / education only. NOT financial advice. No signal is
guaranteed. Trading risks substantial loss. Verify every signal yourself.
"""
import argparse
import atexit
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("ERROR: pip install yfinance pandas numpy", file=sys.stderr)
    sys.exit(1)

from ote_strategy import (run_strategy, _atr, _fractal_swings, find_fvgs,
                          find_order_blocks, find_liquidity_sweeps,
                          htf_bias, in_killzone, ote_zones, price_in_ote, Trade,
                          build_levels, strong_confirmation, sr_chart_data,
                          detect_sr_levels, recent_sweep, inverse_fvg,
                          trendline_break)
from deriv_data import DERIV_SYMBOLS, fetch_deriv

STATE_FILE = "scanner_state.json"
LOG_FILE = "signals_log.jsonl"
LOCK_FILE = "/tmp/ote_scanner.lock"


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
# Crypto is recognised by its Yahoo suffix and scanned 24/7 (no killzone gate).
CRYPTO_SUFFIXES = ("-USD", "-USDT", "-BTC", "-ETH")


def _is_crypto(symbol: str) -> bool:
    return str(symbol).upper().endswith(CRYPTO_SUFFIXES)


# Friendly names shown on charts and in the Telegram caption.
SYMBOL_LABELS = {
    "BTC-USD": "BTCUSD", "ETH-USD": "ETHUSD", "ETH-BTC": "ETHBTC",
    "ETH-EUR": "ETHEUR", "ETH-GBP": "ETHGBP", "SOL-USD": "SOLUSD",
    "XRP-USD": "XRPUSD", "BNB-USD": "BNBUSD", "ADA-USD": "ADAUSD",
    "DOGE-USD": "DOGEUSD", "LTC-USD": "LTCUSD", "AVAX-USD": "AVAXUSD",
    "DOT-USD": "DOTUSD", "LINK-USD": "LINKUSD", "TRX-USD": "TRXUSD",
    "BCH-USD": "BCHUSD", "XLM-USD": "XLMUSD", "ATOM-USD": "ATOMUSD",
    "GC=F": "XAUUSD",
}


def _label(symbol: str) -> str:
    return SYMBOL_LABELS.get(symbol, symbol)


def acquire_lock() -> bool:
    """Prevent two scanner instances from running at once (which duplicates
    signals). Returns False if another live instance already holds the lock."""
    if os.path.exists(LOCK_FILE):
        try:
            pid = int(open(LOCK_FILE).read().strip())
            os.kill(pid, 0)  # raises if the process is not alive
            print(f"Another scanner is already running (pid {pid}). Exiting.",
                  file=sys.stderr)
            return False
        except (ProcessLookupError, ValueError, OSError):
            pass  # stale lock, take it over
    with open(LOCK_FILE, "w") as f:
        f.write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(LOCK_FILE) and
                    int(open(LOCK_FILE).read().strip() or 0) == os.getpid() and
                    os.remove(LOCK_FILE))
    return True

# Default instruments: crypto, FX, gold and indices.
# Crypto trades 24/7; FX/gold/indices are only scanned inside killzones.
DEFAULT_SYMBOLS = [
    # Crypto (incl. the ETH pairs)
    "BTC-USD", "ETH-USD", "ETH-BTC", "ETH-EUR", "ETH-GBP", "SOL-USD",
    "XRP-USD", "BNB-USD", "ADA-USD", "DOGE-USD", "LTC-USD", "AVAX-USD",
    "DOT-USD", "LINK-USD", "TRX-USD", "BCH-USD", "XLM-USD", "ATOM-USD",
    # FX majors
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X", "NZDUSD=X",
    "USDCAD=X",
    # Gold
    "GC=F",
    # Equity / regional indices
    "^GSPC", "^NDX", "^DJI", "^RUT", "^GDAXI", "^FTSE", "^N225",
    "^HSI", "^AXJO", "^FCHI", "^STOXX50E", "^IBEX", "^KS11",
]

# timeframe -> (higher-timeframe for bias, yfinance max period allowed)
TF_CONFIG = {
    "1m":  ("5m",  "7d"),
    "5m":  ("15m", "60d"),
    "15m": ("1h",  "60d"),
    "30m": ("1h",  "60d"),
    "1h":  ("1d",  "730d"),
}


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"open_positions": {}, "seen_entries": []}


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def _chat_list(raw) -> list:
    """Split a comma/space separated chat-id string into a clean list. Accepts a
    list/tuple/set as-is. Lets TELEGRAM_CHAT hold several ids (owner + group +
    users) so every one of them receives signals."""
    if isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        items = str(raw or "").replace(",", " ").split()
    return [str(c).strip() for c in items if str(c).strip()]


def subscribers(state: dict) -> dict:
    """chat_id -> {"name", "active", "added"}. Every chat the bot was added to,
    plus every user/group that sent /start, becomes a signal recipient."""
    return state.setdefault("subscribers", {})


def broadcast_chats(state: dict, owner_chat, extra=()) -> list:
    """Ordered, de-duplicated list of chats a signal is delivered to: the owner
    chat(s) named in TELEGRAM_CHAT/TELEGRAM_EXTRA_CHATS plus every active
    subscriber (users, groups and channels) kept in the state file."""
    out = []

    def add(c):
        c = str(c) if c else ""
        if c and c not in out:
            out.append(c)

    for c in _chat_list(owner_chat):
        add(c)
    for c in _chat_list(extra):
        add(c)
    for cid, info in subscribers(state).items():
        if info.get("active", True):
            add(cid)
    return out


def append_log(signal: dict):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(signal, default=str) + "\n")


def fetch_recent(symbol: str, ltf: str, htf: str, period: str):
    # Deriv synthetics come from a different data source (WebSocket API).
    if symbol in DERIV_SYMBOLS:
        return fetch_deriv(symbol, ltf, htf)
    df_ltf = yf.download(symbol, period=period, interval=ltf, progress=False,
                         auto_adjust=True)
    df_htf = yf.download(symbol, period=period, interval=htf, progress=False,
                         auto_adjust=True)
    for df in (df_ltf, df_htf):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
    # align to required columns
    df_ltf = df_ltf[[c for c in ["open", "high", "low", "close"] if c in df_ltf.columns]]
    df_htf = df_htf[[c for c in ["open", "high", "low", "close"] if c in df_htf.columns]]
    df_ltf = df_ltf.dropna()
    df_htf = df_htf.dropna()
    return df_ltf, df_htf


# The support/resistance map is always built on at least 15m candles: a 5m
# signal's map is drawn from 15m data; every other timeframe uses its own.
SR_SOURCE_TF = {"5m": "15m"}


def sr_source_tf(tf: str) -> str:
    return SR_SOURCE_TF.get(tf, tf)


def fetch_sr_source(symbol: str, tf: str, df_ltf):
    """Return the dataframe the S/R map is built from (>= 15m candles)."""
    src = sr_source_tf(tf)
    if src == tf:
        return df_ltf
    htf, period = TF_CONFIG[src]
    df, _ = fetch_recent(symbol, src, htf, period)
    return df


def find_new_signal(df_ltf, df_htf, symbol, tf, rr, min_confluence, window=400,
                    strict=False):
    """Reversal model: liquidity sweep -> inverse FVG -> break of trendline ->
    target key levels.

      1. Liquidity sweep: price takes a prior swing low (SSL, bullish setup) or
         swing high (BSL, bearish setup) then closes back inside the range.
      2. Inverse FVG: an FVG whose polarity has flipped (a bearish FVG reclaimed
         as support for a long; a bullish FVG lost as resistance for a short),
         then retested.
      3. Break of trendline: the descending resistance line (long) / ascending
         support line (short) is broken by a candle close.
      4. Target: the next key support/resistance level.

    Crypto is scanned 24/7; FX/gold/indices only inside killzones.
    Returns a signal dict or None.
    """
    # Bound the analysis window so intraday (1m-30m) scans stay fast.
    if len(df_ltf) > window:
        df_ltf = df_ltf.iloc[-window:]
    atr = _atr(df_ltf, 14)
    swing_highs, swing_lows = _fractal_swings(df_ltf, lookback=3)
    fvgs = find_fvgs(df_ltf)
    sweeps = find_liquidity_sweeps(df_ltf, swing_highs, swing_lows)
    bias = htf_bias(df_htf)

    i = len(df_ltf) - 1
    ts = df_ltf.index[i]
    price = float(df_ltf["close"].values[i])

    # Crypto trades around the clock; everything else only inside killzones.
    if not _is_crypto(symbol) and not in_killzone(ts):
        return None

    # The model itself picks the direction: a swept low + reclaimed FVG points
    # up (long); a swept high + lost FVG points down (short). Try both and keep
    # the one with the most model components present.
    best = None
    for direction in ("long", "short"):
        sweep = recent_sweep(sweeps, i, direction)
        ifvg = inverse_fvg(df_ltf, fvgs, i, direction)
        tl = trendline_break(df_ltf, swing_highs, swing_lows, i, direction, atr=atr)

        model = []
        if sweep is not None:
            model.append(f"Sweep({sweep.kind})")
        if ifvg is not None:
            model.append("Inverse FVG")
        if tl is not None:
            model.append("Trendline Break")
        if len(model) < min_confluence:
            continue

        # Stop sits beyond the invalidation: the swept extreme / far edge of the
        # inverse FVG zone.
        if direction == "long":
            lvls = [v for v in (sweep.price if sweep else None,
                                ifvg["bottom"] if ifvg else None) if v is not None]
            struct_low = min(lvls) if lvls else float(df_ltf["low"].iloc[-10:].min())
            struct_high = float(df_ltf["high"].iloc[-10:].max())
        else:
            lvls = [v for v in (sweep.price if sweep else None,
                                ifvg["top"] if ifvg else None) if v is not None]
            struct_high = max(lvls) if lvls else float(df_ltf["high"].iloc[-10:].max())
            struct_low = float(df_ltf["low"].iloc[-10:].min())

        lvv = build_levels(direction, price, atr[i], struct_low, struct_high, rr)
        if lvv is None:
            continue
        stop, tp1, tp2, risk = lvv

        # Target the next key level: snap TP2 to the nearest S/R level in the
        # trade direction when it sits beyond TP1 and is not absurdly far.
        levels, _tol = detect_sr_levels(df_ltf, price)
        key_level = None
        cands = [l for l in levels
                 if ((l["price"] > price) if direction == "long"
                     else (l["price"] < price))]
        if cands:
            key_level = min(cands, key=lambda l: abs(l["price"] - price))["price"]
            beyond = (key_level > tp1) if direction == "long" else (key_level < tp1)
            if beyond and abs(key_level - price) <= max(6.0 * risk, 0.06 * price):
                tp2 = key_level

        cand, ict = strong_confirmation(df_ltf, i, direction, sweeps, atr)
        if strict and not (cand and ict):
            continue

        score = len(model) + (1 if (cand and ict) else 0)
        if best is None or score > best[0]:
            best = (score, direction, sweep, ifvg, tl, stop, tp1, tp2, risk,
                    key_level, cand, ict)

    if best is None:
        return None

    (_score, direction, sweep, ifvg, tl, stop, tp1, tp2, risk, key_level,
     cand, ict) = best
    m = len(df_ltf)

    confluence = []
    if sweep is not None:
        confluence.append(f"Sweep({sweep.kind})")
    if ifvg is not None:
        confluence.append("Inverse FVG")
    if tl is not None:
        confluence.append("Trendline Break")
    if cand and ict:
        confluence += [f"Candle:{cand}", f"ICT:{ict}"]

    # --- Human-readable, step-by-step read of the setup (Telegram analysis) ---
    analysis = []
    if sweep is not None:
        ago = (m - 1) - sweep.index
        side = "sell-side (SSL)" if sweep.kind == "SSL" else "buy-side (BSL)"
        analysis.append(f"1) Liquidity sweep: {side} @ {sweep.price:.5g} taken "
                        f"{ago} bar{'s' if ago != 1 else ''} ago")
    if ifvg is not None:
        gap = "bearish" if direction == "long" else "bullish"
        analysis.append(f"2) Inverse FVG: {gap} FVG "
                        f"{ifvg['bottom']:.5g}-{ifvg['top']:.5g} flipped & retested")
    if tl is not None:
        kind = ("descending resistance" if direction == "long"
                else "ascending support")
        bo = (m - 1) - tl["break_index"]
        analysis.append(f"3) Break of trendline: {kind} line broken "
                        f"{bo} bar{'s' if bo != 1 else ''} ago")
    tgt = f"{key_level:.5g}" if key_level is not None else f"{tp2:.5g}"
    analysis.append(f"4) Target: key level @ {tgt}")

    return {
        "type": "ENTRY", "symbol": symbol, "label": _label(symbol),
        "timeframe": tf, "direction": direction, "bar_time": str(ts),
        "entry": round(price, 5), "stop": round(stop, 5),
        "tp1": round(tp1, 5), "target": round(tp2, 5), "rr": rr,
        "htf_bias": bias,
        "key_level": round(key_level, 5) if key_level is not None else None,
        # Chart context: the sweep, the inverse FVG zone and the trendline.
        "sweep_kind": sweep.kind if sweep else None,
        "sweep_price": round(sweep.price, 5) if sweep else None,
        "sweep_offset": int((m - 1) - sweep.index) if sweep else None,
        "ifvg_top": round(ifvg["top"], 5) if ifvg else None,
        "ifvg_bottom": round(ifvg["bottom"], 5) if ifvg else None,
        "ifvg_offset": int((m - 1) - ifvg["index"]) if ifvg else None,
        "ifvg_retest_offset": int((m - 1) - ifvg["retest_index"]) if ifvg else None,
        "trendline": ({"slope": tl["slope"],
                       "value_at_last": tl["slope"] * (m - 1) + tl["intercept"],
                       "start_offset": int((m - 1) - tl["from_index"]),
                       "break_offset": int((m - 1) - tl["break_index"])}
                      if tl else None),
        "analysis": analysis,
        "confluence": confluence,
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


def check_open_position(pos: dict, df_ltf) -> dict | None:
    last = df_ltf.iloc[-1]
    hi, lo = float(last["high"]), float(last["low"])
    long = pos["direction"] == "long"
    stop, tp2 = pos["stop"], pos["target"]
    tp1 = pos.get("tp1")
    hit_stop = (lo <= stop) if long else (hi >= stop)
    hit_tp2 = (hi >= tp2) if long else (lo <= tp2)
    hit_tp1 = tp1 is not None and ((hi >= tp1) if long else (lo <= tp1))
    if hit_stop:
        return _exit_signal(pos, "be" if pos.get("tp1_hit") else "loss", stop)
    if hit_tp2:
        return _exit_signal(pos, "win", tp2)
    if hit_tp1 and not pos.get("tp1_hit"):
        return _partial_signal(pos, tp1)
    return None


def _partial_signal(pos, price):
    return {
        "type": "TP1", "symbol": pos["symbol"], "timeframe": pos.get("timeframe"),
        "direction": pos["direction"], "entry": pos["entry"], "exit": round(price, 5),
        "stop": pos.get("stop"), "target": pos.get("target"), "tp1": pos.get("tp1"),
        "swing_high": pos.get("swing_high"), "swing_low": pos.get("swing_low"),
        "swing_high_offset": pos.get("swing_high_offset"),
        "swing_low_offset": pos.get("swing_low_offset"),
        "ote_top": pos.get("ote_top"), "ote_bottom": pos.get("ote_bottom"),
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


def _exit_signal(pos, outcome, price):
    return {
        "type": "EXIT", "symbol": pos["symbol"], "timeframe": pos.get("timeframe"),
        "direction": pos["direction"], "outcome": outcome,
        "entry": pos["entry"], "exit": round(price, 5),
        "stop": pos.get("stop"), "target": pos.get("target"), "tp1": pos.get("tp1"),
        "rr": pos.get("rr"),
        "swing_high": pos.get("swing_high"), "swing_low": pos.get("swing_low"),
        "swing_high_offset": pos.get("swing_high_offset"),
        "swing_low_offset": pos.get("swing_low_offset"),
        "ote_top": pos.get("ote_top"), "ote_bottom": pos.get("ote_bottom"),
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------- #
# Delivery
# --------------------------------------------------------------------------- #
def _format(signal: dict) -> str:
    if signal["type"] == "ENTRY":
        label = signal.get("label") or signal["symbol"]
        side = "BUY" if signal["direction"] == "long" else "SELL"
        head = (f"{label}  {signal.get('timeframe')}  {side}\n"
                f"Entry {signal['entry']} | SL {signal['stop']}\n"
                f"TP1 {signal.get('tp1')} (1R - take 50%) | TP2 {signal['target']}")
        analysis = signal.get("analysis") or []
        if analysis:
            return head + "\n\nAnalysis (reversal model):\n" + "\n".join(analysis)
        why = (f"\nConfluence: {' + '.join(signal.get('confluence', []))}"
               if signal.get("confluence") else "")
        return head + why
    if signal["type"] == "TP1":
        label = signal.get("label") or signal["symbol"]
        return (f"{label}  {signal.get('timeframe')}  "
                f"{signal['direction'].upper()} — TP1 HIT\n"
                f"Entry {signal['entry']} | TP1 {signal['exit']} "
                f"(banked 50%, SL -> breakeven)\nRunning to TP2 {signal.get('target')}")
    label = signal.get("label") or signal["symbol"]
    return (f"{label}  {signal.get('timeframe')}  "
            f"{signal['direction'].upper()} -> {signal['outcome'].upper()}\n"
            f"Entry {signal['entry']} | Exit {signal['exit']}")


def send_telegram(signal: dict, token: str, chat: str):
    try:
        import urllib.request
        import urllib.parse
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat, "text": _format(signal)}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except Exception as e:
        print(f"  (telegram send failed: {e})", file=sys.stderr)


def send_telegram_text(token, chat, text):
    """Send a plain text reply (used for bot commands)."""
    try:
        import urllib.request
        import urllib.parse
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat, "text": text,
                                       "disable_web_page_preview": "true"}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except Exception as e:
        print(f"  (telegram reply failed: {e})", file=sys.stderr)


def _post_photo(path, caption, token, chat):
    """Upload `path` to Telegram as a photo with `caption`."""
    import urllib.request, uuid
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        img = f.read()
    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"chart.png\"\r\nContent-Type: image/png\r\n\r\n".encode())
    parts.append(img)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendPhoto", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    urllib.request.urlopen(req, timeout=25)


def send_telegram_photo(signal, df_ltf, token, chat, df_sr=None):
    """Render a TradingView-style chart and send it with the signal as caption.
    A secondary support/resistance chart is sent afterwards for every scanned
    timeframe; that map is built on at least 15m candles (``df_sr``), the same
    data the direction decision used."""
    try:
        import tempfile, os as _os
        from chart import render_chart
        path = _os.path.join(tempfile.gettempdir(),
                             f"sig_{signal.get('symbol','x')}_{signal.get('timeframe','')}.png")
        render_chart(df_ltf, signal, path)
        _post_photo(path, _format(signal), token, chat)
        # Secondary image: support/resistance map (built on >=15m candles).
        tf = str(signal.get("timeframe"))
        if df_sr is None:
            try:
                df_sr = (df_ltf if sr_source_tf(tf) == tf
                         else fetch_sr_source(signal.get("symbol"), tf, df_ltf))
            except Exception as e:
                print(f"  (S/R source fetch failed: {e})", file=sys.stderr)
                df_sr = df_ltf
        send_telegram_sr_photo(signal, df_sr, token, chat)
    except Exception as e:
        print(f"  (telegram photo failed: {e})", file=sys.stderr)


def send_telegram_sr_photo(signal, df_sr, token, chat):
    """Secondary image: candlesticks with resistance (red) / support (green)
    levels highlighted over at least 150 candles, the last retest before the
    signal, and the trade plan (Entry/SL/TP1/TP2). The candles come from at
    least 15m data (a 5m signal's map is drawn from 15m candles)."""
    try:
        import tempfile, os as _os
        from chart import render_sr_chart
        tf = str(signal.get("timeframe", ""))
        src = sr_source_tf(tf)
        path = _os.path.join(
            tempfile.gettempdir(),
            f"sr_{signal.get('symbol','x')}_{tf}.png")
        render_sr_chart(df_sr, signal, path, src_tf=src)
        # Caption mirrors what is annotated on the chart (same 150-bar window).
        _d, _levels, _tol, retest = sr_chart_data(df_sr)
        retest_txt = (f"\nLast retest before signal: {retest['kind'].upper()} "
                      f"@ {retest['price']:.5g}" if retest else
                      "\nLast retest before signal: none found")
        tag = f"S/R MAP [{src}]" + (f" (for {tf} signal)" if src != tf else "")
        caption = (f"{tag} {signal.get('symbol')} "
                   f"{signal.get('direction','').upper()}"
                   f"\nEntry {signal.get('entry')} | SL {signal.get('stop')}"
                   f"\nTP1 {signal.get('tp1')} | TP2 {signal.get('target')}"
                   f"\nGreen = support | Red = resistance{retest_txt}")
        _post_photo(path, caption, token, chat)
    except Exception as e:
        print(f"  (telegram S/R photo failed: {e})", file=sys.stderr)


def emit(signal: dict, webhook, tg_token, tg_chat, df_ltf=None, df_sr=None):
    print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z] " + _format(signal).replace("\n", " | "),
          flush=True)
    append_log(signal)
    if tg_token and tg_chat:
        chats = tg_chat if isinstance(tg_chat, (list, tuple, set)) else [tg_chat]
        for c in chats:
            if not c:
                continue
            if df_ltf is not None:
                send_telegram_photo(signal, df_ltf, tg_token, c, df_sr=df_sr)
            else:
                send_telegram(signal, tg_token, c)
    if webhook:
        try:
            import urllib.request
            req = urllib.request.Request(webhook, data=json.dumps(signal).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
        except Exception as e:
            print(f"  (webhook failed: {e})", file=sys.stderr)


HELP_TEXT = (
    "OTE Signal Bot — commands\n"
    "Signals\n"
    "  /status    — scanner status & open positions\n"
    "  /positions — list open trades\n"
    "  /last      — last 5 signals\n"
    "  /symbols   — instruments being scanned\n"
    "  /stats     — signal counts from the log\n"
    "  /test      — send a sample signal with chart\n"
    "Info\n"
    "  /id        — show this chat / user id\n"
    "  /help      — this message\n"
    "Admin only\n"
    "  /subs                — list signal subscribers\n"
    "  /addchat <chat_id>   — add a chat/group as a signal recipient\n"
    "  /mute  /unmute       — pause / resume alerts\n"
    "  /autojoin on|off     — auto-approve join requests\n"
    "  /pending             — list recent signal requests & status\n"
    "  /approve <user_id>   — approve a join request\n"
    "  /decline <user_id>   — decline a join request\n"
    "  /broadcast <text>    — post a message to the channel\n"
)

# What a regular subscriber sees: they can only pause or resume their own feed.
SUBSCRIBER_HELP_TEXT = (
    "OTE Signal Bot — you are subscribed to signals.\n"
    "  /pause  (or /stop)  — stop receiving signals\n"
    "  /resume (or /start) — start receiving signals again\n"
    "  /id                 — show this chat / user id\n"
)

# Commands a non-admin subscriber may use (everything else is admin-only).
SUBSCRIBER_COMMANDS = {"/id", "/help", "/start", "/resume", "/pause", "/stop"}


def _tg_call(token, method, **params):
    """Call any Telegram Bot API method. Returns the parsed JSON (or ok=False)."""
    try:
        import urllib.request
        import urllib.parse
        url = f"https://api.telegram.org/bot{token}/{method}"
        data = urllib.parse.urlencode(params).encode()
        with urllib.request.urlopen(urllib.request.Request(url, data=data),
                                    timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"  (tg {method} failed: {e})", file=sys.stderr)
        return {"ok": False, "description": str(e)}



def _recent_signals(n=5):
    if not os.path.exists(LOG_FILE):
        return []
    out = []
    with open(LOG_FILE) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out[-n:]


def _command_reply(cmd, state, cfg):
    """Build the text reply for a command (state may be mutated for mute)."""
    if cmd in ("/start", "/help"):
        return HELP_TEXT
    if cmd == "/status":
        ops = state.get("open_positions", {})
        return (f"Status: {'MUTED' if state.get('muted') else 'active'}\n"
                f"Symbols: {len(cfg.get('symbols', []))} | "
                f"TF: {','.join(cfg.get('timeframes', []))}\n"
                f"Open positions: {len(ops)}\n"
                f"Last scan: {state.get('last_scan', 'n/a')}")
    if cmd == "/positions":
        ops = state.get("open_positions", {})
        if not ops:
            return "No open positions."
        lines = [f"{k} {p['direction'].upper()} entry {p['entry']} "
                 f"SL {p['stop']} TP2 {p['target']}"
                 + (" [TP1 hit]" if p.get("tp1_hit") else "")
                 for k, p in list(ops.items())[:15]]
        return "Open positions:\n" + "\n".join(lines)
    if cmd == "/last":
        sigs = _recent_signals(5)
        if not sigs:
            return "No signals logged yet."
        return "Last signals:\n" + "\n".join(
            f"{s.get('symbol')} {s.get('timeframe','')} {s.get('type','')} "
            f"{(s.get('direction') or '').upper()} @ {s.get('entry', s.get('exit',''))}"
            for s in sigs)
    if cmd == "/symbols":
        return "Scanning: " + ", ".join(cfg.get("symbols", []))
    if cmd == "/stats":
        sigs = _recent_signals(10_000)
        from collections import Counter
        c = Counter(s.get("type", "?") for s in sigs)
        return (f"Logged signals: {len(sigs)} total "
                f"(ENTRY {c.get('ENTRY',0)}, TP1 {c.get('TP1',0)}, "
                f"EXIT {c.get('EXIT',0)})")
    if cmd == "/mute":
        return "Muted — no more signal alerts until /unmute."
    if cmd == "/unmute":
        return "Unmuted — signal alerts resumed."
    return "Unknown command. Send /help."


def handle_commands(token, chat, cfg):
    """Poll Telegram for commands + join requests, reply/act. Returns count."""
    if not token:
        return 0
    admins = {str(a) for a in cfg.get("admins", []) if str(a).strip()}
    if chat:
        admins.add(str(chat))
    state = load_state()
    off = state.get("tg_offset", 0)
    # The getUpdates offset is per-bot. If the token (bot) changed, the stored
    # offset belongs to the previous bot and would silently suppress every new
    # update. Detect the bot identity and reset the offset when it changes.
    me = _tg_call(token, "getMe")
    bot_id = str((me.get("result") or {}).get("id", "")) if me.get("ok") else ""
    if not bot_id:
        bot_id = str(state.get("tg_bot_id", ""))
    if bot_id and str(state.get("tg_bot_id", "")) != bot_id:
        if off:
            print(f"  bot changed -> resetting command offset (was {off})")
        off = 0
    if bot_id:
        state["tg_bot_id"] = bot_id
    handled = 0
    try:
        import urllib.request
        url = (f"https://api.telegram.org/bot{token}/getUpdates?offset={off}&timeout=0")
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read().decode())
    except Exception as e:
        print(f"  (command poll failed: {e})", file=sys.stderr)
        return 0

    joins = state.get("joins", [])
    autojoin = state.get("autojoin", cfg.get("autojoin", True))

    for upd in data.get("result", []):
        off = max(off, upd.get("update_id", 0) + 1)

        # --- membership join requests ---
        jr = upd.get("chat_join_request")
        if jr:
            frm = jr.get("from") or {}
            uid = str(frm.get("id", ""))
            jc = str((jr.get("chat") or {}).get("id", ""))
            cht = (jr.get("chat") or {}).get("title", "")
            name = (frm.get("first_name", "") +
                    (" @" + frm["username"] if frm.get("username") else "")).strip()
            if autojoin and uid and jc:
                res = _tg_call(token, "approveChatJoinRequest", chat_id=jc, user_id=uid)
                status = "approved" if res.get("ok") else f"failed ({res.get('description')})"
            else:
                status = "pending"
            joins.append({"uid": uid, "chat": jc, "name": name, "status": status})
            handled += 1
            # Approving a request adds the user AND the channel/group they asked
            # to join to the signal recipients.
            subs = subscribers(state)
            _now = datetime.now(timezone.utc).isoformat()
            if jc:
                subs.setdefault(jc, {"name": cht or jc, "active": True, "added": _now})
            if uid:
                subs.setdefault(uid, {"name": name or uid, "active": True, "added": _now})
            # Surface every request to the admin's chat so nothing is approved or
            # held without them seeing it. Pending ones get one-tap commands.
            who = name or uid
            if status == "pending":
                send_telegram_text(token, chat,
                    f"New signal request: {who}\nUser id: {uid}"
                    + (f"\nChat: {cht} ({jc})" if cht else (f"\nChat: {jc}" if jc else ""))
                    + f"\n\nApprove: /approve {uid}\nDecline: /decline {uid}")
            else:
                send_telegram_text(token, chat,
                    f"Signal request ({status}): {who} (user id {uid})")
            continue

        # --- the bot was added to (or removed from) a group / channel ---
        mcm = upd.get("my_chat_member")
        if mcm:
            ch = mcm.get("chat") or {}
            cid = str(ch.get("id", ""))
            newst = (mcm.get("new_chat_member") or {}).get("status", "")
            subs = subscribers(state)
            if cid and newst in ("member", "administrator"):
                subs.setdefault(cid, {"name": ch.get("title", cid), "active": True,
                                      "added": datetime.now(timezone.utc).isoformat()})
                send_telegram_text(token, chat,
                    f"Connected: {ch.get('title', cid)} (chat {cid}) — "
                    "signals will be sent here.")
            elif cid and newst in ("left", "kicked"):
                if cid in subs:
                    subs[cid]["active"] = False
            handled += 1
            continue

        msg = upd.get("message") or upd.get("channel_post") or {}
        mchat = msg.get("chat") or {}
        chat_id = str(mchat.get("id", ""))
        text = (msg.get("text") or "").strip()
        # Anyone the bot hears from (a user DMing it, or a group it was added to)
        # becomes a signal recipient automatically — no /start required. An
        # explicit /pause still wins because setdefault never overwrites it.
        if chat_id:
            _frm = msg.get("from") or {}
            _nm = ((_frm.get("first_name", "") +
                    (" @" + _frm["username"] if _frm.get("username") else "")).strip()
                   or mchat.get("title", "") or chat_id)
            subscribers(state).setdefault(chat_id, {
                "name": _nm, "active": True,
                "added": datetime.now(timezone.utc).isoformat()})
        if not text.startswith("/"):
            continue
        sender = str((msg.get("from") or {}).get("id", ""))
        is_admin = (chat_id in admins) or (sender in admins)
        parts = text.split()
        cmd = parts[0].lower().split("@")[0]
        args = parts[1:]
        if not is_admin and cmd not in SUBSCRIBER_COMMANDS:
            send_telegram_text(token, chat_id,
                "Subscribers can pause or resume with /pause and /resume.")
            handled += 1
            continue

        if cmd in ("/start", "/resume", "/pause", "/stop"):
            if is_admin and cmd == "/start":
                send_telegram_text(token, chat_id, HELP_TEXT)
            else:
                # A subscriber controls only their own feed: resume or pause.
                active = cmd in ("/start", "/resume")
                frm = msg.get("from") or {}
                title = (msg.get("chat") or {}).get("title", "")
                who = ((frm.get("first_name", "") +
                        (" @" + frm["username"] if frm.get("username") else "")).strip()
                       or title or chat_id)
                subs = subscribers(state)
                subs[chat_id] = {
                    "name": who, "active": active,
                    "added": subs.get(chat_id, {}).get(
                        "added", datetime.now(timezone.utc).isoformat())}
                send_telegram_text(token, chat_id,
                    ("Subscribed — signals will be sent here.\n" if active else
                     "Paused — no more signals will be sent here.\n")
                    + SUBSCRIBER_HELP_TEXT)
                if active and str(chat_id) != str(chat):
                    send_telegram_text(token, chat,
                        f"New subscriber: {who} (chat {chat_id})")
            handled += 1
            continue

        if cmd == "/id":
            send_telegram_text(token, chat_id, f"chat id: {chat_id}\nuser id: {sender}")
        elif cmd == "/help":
            send_telegram_text(token, chat_id,
                               HELP_TEXT if is_admin else SUBSCRIBER_HELP_TEXT)
        elif cmd == "/subs":
            subs = subscribers(state)
            lines = [f"{c} — {i.get('name')} "
                     f"[{'ON' if i.get('active', True) else 'paused'}]"
                     for c, i in subs.items()]
            send_telegram_text(token, chat_id,
                ("Signal subscribers:\n" + "\n".join(lines)) if lines
                else "No subscribers yet.")
        elif cmd == "/addchat":
            if args:
                cid = args[0]
                subscribers(state)[cid] = {
                    "name": args[1] if len(args) > 1 else cid, "active": True,
                    "added": datetime.now(timezone.utc).isoformat()}
                send_telegram_text(token, chat_id,
                    f"Added chat {cid} to signal recipients.")
            else:
                send_telegram_text(token, chat_id, "Usage: /addchat <chat_id> [name]")
        elif cmd == "/test":
            run_test(token, chat_id, None)
        elif cmd == "/broadcast":
            if args:
                send_telegram_text(token, chat, " ".join(args))
                send_telegram_text(token, chat_id, "Posted to the channel.")
            else:
                send_telegram_text(token, chat_id, "Usage: /broadcast <text>")
        elif cmd == "/autojoin":
            on = (args[0].lower() in ("on", "1", "yes")) if args else (not autojoin)
            state["autojoin"] = on
            autojoin = on
            send_telegram_text(token, chat_id,
                               f"Auto-approve join requests: {'ON' if on else 'OFF'}")
        elif cmd == "/pending":
            recent = joins[-15:]
            send_telegram_text(token, chat_id,
                ("Recent signal requests (user_id name — status):\n" +
                 "\n".join(f"{j['uid']} {j['name']} — {j['status']}" for j in recent)) if recent
                else "No signal requests recorded yet.")
        elif cmd in ("/approve", "/decline"):
            if not args:
                send_telegram_text(token, chat_id, f"Usage: {cmd} <user_id>")
            else:
                uid = args[0]
                jc = next((j["chat"] for j in reversed(joins) if j["uid"] == uid), chat)
                method = ("approveChatJoinRequest" if cmd == "/approve"
                          else "declineChatJoinRequest")
                res = _tg_call(token, method, chat_id=jc, user_id=uid)
                send_telegram_text(token, chat_id,
                    f"{cmd[1:]} {uid}: " +
                    ("ok" if res.get("ok") else str(res.get("description"))))
        elif cmd in ("/mute", "/unmute"):
            state["muted"] = (cmd == "/mute")
            send_telegram_text(token, chat_id, _command_reply(cmd, state, cfg))
        else:
            send_telegram_text(token, chat_id, _command_reply(cmd, state, cfg))
        handled += 1

    state["tg_offset"] = off
    state["joins"] = joins[-50:]
    save_state(state)
    print(f"  commands handled: {handled}")
    return handled


def scan_once(symbols, timeframes, rr, min_confluence, webhook, tg_token, tg_chat,
              extra_chats=(), strict=False):
    # Answer any pending bot commands first (so /status etc. are responsive).
    handle_commands(tg_token, tg_chat,
                    {"symbols": symbols, "timeframes": timeframes, "rr": rr,
                     "admins": [x.strip() for x in
                                os.environ.get("TELEGRAM_ADMIN", "").split(",") if x.strip()],
                     "autojoin": os.environ.get("TELEGRAM_AUTOJOIN", "1") != "0"})
    state = load_state()
    muted = state.get("muted", False)
    open_positions = state.get("open_positions", {})
    seen = set(state.get("seen_entries", []))
    # Deliver every signal to the configured chat(s) plus every active subscriber.
    chats = broadcast_chats(state, tg_chat, extra_chats)

    for symbol in symbols:
        for tf in timeframes:
            htf, period = TF_CONFIG[tf]
            try:
                df_ltf, df_htf = fetch_recent(symbol, tf, htf, period)
            except Exception as e:
                print(f"  (fetch failed {symbol} {tf}: {e})", file=sys.stderr)
                continue
            if len(df_ltf) < 60 or len(df_htf) < 60:
                continue

            key = f"{symbol}|{tf}"
            # Same S/R source the direction decision and chart use (>=15m candles).
            df_sr = df_htf if sr_source_tf(tf) != tf else df_ltf
            pos = open_positions.get(key)
            if pos:
                exit_sig = check_open_position(pos, df_ltf)
                if exit_sig:
                    if not muted:
                        emit(exit_sig, webhook, tg_token, chats, df_ltf=df_ltf,
                             df_sr=df_sr)
                    else:
                        print(f"[muted] {_format(exit_sig).splitlines()[0]}")
                    if exit_sig["type"] == "EXIT":
                        open_positions.pop(key, None)
                    else:                       # TP1 partial -> keep running to TP2
                        pos["tp1_hit"] = True
                        pos["stop"] = pos["entry"]   # SL to breakeven
                        open_positions[key] = pos
                    continue

            sig = find_new_signal(df_ltf, df_htf, symbol, tf, rr, min_confluence,
                                  strict=strict)
            if sig and key not in open_positions:
                k = f"{key}|{sig['bar_time']}|{sig['direction']}"
                if k not in seen:
                    if not muted:
                        emit(sig, webhook, tg_token, chats, df_ltf=df_ltf,
                             df_sr=df_sr)
                    else:
                        print(f"[muted] {_format(sig).splitlines()[0]}")
                    seen.add(k)
                    open_positions[key] = sig

    state["open_positions"] = open_positions
    state["seen_entries"] = list(seen)[-500:]
    state["last_scan"] = datetime.now(timezone.utc).isoformat()
    save_state(state)


def _sample_from_data(df, symbol, tf, df_sr=None):
    """Build a realistic reversal-model sample (liquidity sweep -> inverse FVG
    -> trendline break -> key level) from live data, so the preview chart shows
    exactly how live signals look."""
    atr = _atr(df, 14)
    sh, sl = _fractal_swings(df, lookback=3)
    fvgs = find_fvgs(df)
    sweeps = find_liquidity_sweeps(df, sh, sl)
    i = len(df) - 1
    price = float(df["close"].iloc[i])
    if len(sh) < 2 and len(sl) < 2:
        return None
    # Same idea as live signals: keep the direction with the most model parts.
    best = None
    for direction in ("long", "short"):
        sweep = recent_sweep(sweeps, i, direction)
        ifvg = inverse_fvg(df, fvgs, i, direction)
        tl = trendline_break(df, sh, sl, i, direction, atr=atr)
        parts = [p for p in (sweep, ifvg, tl) if p is not None]
        # Prefer the direction that also has a trendline break, so the preview
        # always demonstrates the drawn trendline.
        if (best is None or len(parts) > best[0]
                or (len(parts) == best[0] and tl is not None and best[4] is None)):
            best = (len(parts), direction, sweep, ifvg, tl)
    _n, direction, sweep, ifvg, tl = best
    if direction == "long":
        lvls = [v for v in (sweep.price if sweep else None,
                            ifvg["bottom"] if ifvg else None) if v is not None]
        struct_low = min(lvls) if lvls else float(df["low"].iloc[-10:].min())
        struct_high = float(df["high"].iloc[-10:].max())
    else:
        lvls = [v for v in (sweep.price if sweep else None,
                            ifvg["top"] if ifvg else None) if v is not None]
        struct_high = max(lvls) if lvls else float(df["high"].iloc[-10:].max())
        struct_low = float(df["low"].iloc[-10:].min())
    lv = build_levels(direction, price, float(atr[i]), struct_low, struct_high, 2.0)
    if lv is None:
        return None
    stop, tp1, tp2, _ = lv
    m = len(df)
    return {
        "type": "ENTRY", "symbol": symbol, "label": _label(symbol),
        "timeframe": tf, "direction": direction, "bar_time": str(df.index[i]),
        "entry": round(price, 5), "stop": round(stop, 5),
        "tp1": round(tp1, 5), "target": round(tp2, 5), "rr": 2.0,
        "htf_bias": "bullish" if direction == "long" else "bearish",
        "key_level": None,
        "sweep_kind": sweep.kind if sweep else None,
        "sweep_price": round(sweep.price, 5) if sweep else None,
        "sweep_offset": int((m - 1) - sweep.index) if sweep else None,
        "ifvg_top": round(ifvg["top"], 5) if ifvg else None,
        "ifvg_bottom": round(ifvg["bottom"], 5) if ifvg else None,
        "ifvg_offset": int((m - 1) - ifvg["index"]) if ifvg else None,
        "ifvg_retest_offset": int((m - 1) - ifvg["retest_index"]) if ifvg else None,
        "trendline": ({"slope": tl["slope"],
                       "value_at_last": tl["slope"] * (m - 1) + tl["intercept"],
                       "start_offset": int((m - 1) - tl["from_index"]),
                       "break_offset": int((m - 1) - tl["break_index"])}
                      if tl else None),
        "analysis": ["Sample setup: liquidity sweep -> inverse FVG -> "
                     "trendline break -> target key level"],
        "confluence": [p for p in (
            "Sweep" if sweep else None,
            "Inverse FVG" if ifvg else None,
            "Trendline Break" if tl else None) if p],
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


def run_test(tg_token, tg_chat, webhook, broadcast=False, extra_chats=()):
    """Send realistic sample alerts (with the swing high/low + OTE chart) through
    the real delivery path so the user sees exactly how signals look. One BUY and
    one SELL are sent when available, so both SL/TP rule orientations are shown.

    With `broadcast=True` the sample is delivered to every subscriber (users,
    groups and channels) plus the owner chat, so everyone can confirm delivery."""
    if broadcast:
        state = load_state()
        chats = broadcast_chats(state, tg_chat, extra_chats)
        subs = subscribers(state)
        print(f"=== TEST BROADCAST -> {len(chats)} recipient(s) ===")
        for c in chats:
            tag = subs.get(c, {}).get("name", "") or "configured chat"
            res = (_tg_call(tg_token, "getChat", chat_id=c).get("result") or {})
            kind = res.get("type", "")
            title = (res.get("title") or res.get("username")
                     or res.get("first_name", ""))
            print(f"  {c}  [{kind}] {tag} {title}")
        print()
    else:
        chats = [tg_chat] if tg_chat else []
    print("=== SIGNAL PREVIEW (exactly how each alert is formatted) ===\n")
    candidates = [("BTC-USD", "5m"), ("ETH-USD", "5m"), ("ETH-BTC", "5m"),
                  ("SOL-USD", "5m"), ("GBPUSD=X", "15m"), ("EURUSD=X", "15m"),
                  ("GC=F", "15m"), ("^N225", "15m")]
    picked = {}  # direction -> (df_ltf, df_sr, sig)
    for symbol, tf in candidates:
        # Stop early only once both directions are covered by samples that
        # actually show a trendline break (so the preview demonstrates it).
        if (len(picked) >= 2
                and all(v[2].get("trendline") for v in picked.values())):
            break
        try:
            htf, period = TF_CONFIG[tf]
            d, d_htf = fetch_recent(symbol, tf, htf, period)
            src = d_htf if sr_source_tf(tf) != tf else d
            s = _sample_from_data(d, symbol, tf, src) if len(d) > 80 else None
            if not s:
                continue
            sd = s["direction"]
            cur = picked.get(sd)
            # Prefer a sample that actually shows a trendline break so the
            # preview always demonstrates the drawn trendline.
            if cur is None or (s.get("trendline") and not cur[2].get("trendline")):
                picked[sd] = (d, src, s)
        except Exception as e:
            print("  (test fetch failed:", e, ")")

    directions = [d for d in ("long", "short") if d in picked]
    if broadcast:
        directions = directions[:1]   # one sample when broadcasting, avoid spam
    sent = 0
    for direction in directions:
        df_ltf, df_sr, sig = picked[direction]
        print("-" * 44)
        print(_format(sig))
        print("-" * 44 + "\n")
        if tg_token:
            for c in chats:
                if c:
                    send_telegram_photo(sig, df_ltf, tg_token, c, df_sr=df_sr)
                    sent += 1

    if not picked:
        now = datetime.now(timezone.utc).isoformat()
        sig = {"type": "ENTRY", "symbol": "BTC-USD", "timeframe": "15m",
               "direction": "short", "bar_time": now, "entry": 81250.5,
               "stop": 81940.0, "tp1": 80561.0, "target": 79871.5, "rr": 2.0,
               "htf_bias": "bearish", "confluence": ["FVG", "Sweep(BSL)"],
               "detected_at": now}
        print(_format(sig) + "\n")
        if tg_token:
            for c in chats:
                if c:
                    send_telegram(sig, tg_token, c)
                    sent += 1

    if tg_token and chats:
        print(f"Sent {sent} message(s) to {len(chats)} chat(s): "
              + ", ".join(str(c) for c in chats))
    else:
        print("No Telegram token configured -> PREVIEW ONLY, nothing was sent.")


def _dispatch_successor():
    """Queue the next scan.yml run so the chain never depends on GitHub's cron
    (which does not fire reliably here). Uses GH_DISPATCH_TOKEN +
    GITHUB_REPOSITORY. With the workflow's concurrency group, the successor stays
    pending and starts when this run ends."""
    token = os.environ.get("GH_DISPATCH_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    ref = os.environ.get("GH_DISPATCH_REF", "main")
    if not (token and repo):
        return
    try:
        import urllib.request
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/actions/workflows/scan.yml/dispatches",
            data=json.dumps({"ref": ref}).encode(),
            headers={"Authorization": f"Bearer {token}",
                     "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json"},
            method="POST")
        urllib.request.urlopen(req, timeout=20).read()
        print("  successor scan dispatched (chain continues).")
    except Exception as e:
        print(f"  (successor dispatch failed: {e})", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Multi-TF OTE+SMC signal scanner")
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--timeframes", default="5m")
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--min-confluence", type=int, default=3)
    ap.add_argument("--strict", action="store_true",
                    help="require a candlestick pattern AND an ICT signal "
                         "(very selective; off by default)")
    ap.add_argument("--interval", type=int, default=60, help="seconds between scans")
    ap.add_argument("--watch", action="store_true", help="loop forever")
    ap.add_argument("--loop", action="store_true",
                    help="run for --max-runtime seconds, scanning every --interval, "
                         "then re-dispatch the next run (GitHub self-chaining)")
    ap.add_argument("--max-runtime", type=int, default=19800,
                    help="seconds to run in --loop mode (default 5h30m)")
    ap.add_argument("--dispatch-every", type=int, default=1800,
                    help="seconds between successor re-dispatches in --loop mode")
    ap.add_argument("--test", action="store_true",
                    help="preview how signals are formatted (no real scan)")
    ap.add_argument("--broadcast", action="store_true",
                    help="with --test: send the sample to every subscriber "
                         "(owner chat, users, groups, channels)")
    ap.add_argument("--commands", action="store_true",
                    help="poll Telegram for bot commands once and exit")
    ap.add_argument("--check-deriv", action="store_true",
                    help="verify Deriv synthetic-index data access and exit")
    ap.add_argument("--webhook", default=None)
    ap.add_argument("--telegram-token", default=None)
    ap.add_argument("--telegram-chat", default=None,
                    help="chat id(s) to send to; comma-separated to reach several "
                         "(owner + group + users) at once")
    ap.add_argument("--extra-chats", default=os.environ.get("TELEGRAM_EXTRA_CHATS", ""),
                    help="extra chats to deliver every signal to (group/user ids), "
                         "comma-separated or space-separated")
    args = ap.parse_args()

    # The primary chat drives admin notices; extra chats only receive signals.
    # Both accept a comma-separated list, so TELEGRAM_CHAT may name several ids.
    _chat_ids = _chat_list(args.telegram_chat)
    tg_chat = _chat_ids[0] if _chat_ids else None
    extra_chats = _chat_ids[1:] + _chat_list(args.extra_chats)

    if args.test:
        run_test(args.telegram_token, tg_chat, args.webhook,
                 broadcast=args.broadcast, extra_chats=extra_chats)
        return

    if args.commands:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
        timeframes = [t.strip() for t in args.timeframes.split(",") if t.strip() in TF_CONFIG]
        handle_commands(args.telegram_token, tg_chat,
                        {"symbols": symbols, "timeframes": timeframes, "rr": args.rr,
                         "admins": [x.strip() for x in
                                    os.environ.get("TELEGRAM_ADMIN", "").split(",")
                                    if x.strip()],
                         "autojoin": os.environ.get("TELEGRAM_AUTOJOIN", "1") != "0"})
        return

    if args.check_deriv:
        from deriv_data import check_connectivity, DERIV_SYMBOLS
        print("Deriv symbols:", ", ".join(f"{k} ({v})" for k, v in DERIV_SYMBOLS.items()))
        msg = check_connectivity()
        print(msg)
        if args.telegram_token and tg_chat:
            send_telegram_text(args.telegram_token, tg_chat, msg)
        return

    if not acquire_lock():
        sys.exit(1)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    timeframes = [t.strip() for t in args.timeframes.split(",") if t.strip() in TF_CONFIG]
    tgt = "Telegram" if (args.telegram_token and tg_chat) else \
          ("webhook" if args.webhook else "console only")
    print(f"Scanner: {symbols} | TF {timeframes} | RR {args.rr} | delivery: {tgt}")
    if tg_chat:
        print(f"Signal recipients: {broadcast_chats(load_state(), tg_chat, extra_chats)}")
    mode = "continuous" if args.watch else ("loop (self-chaining)" if args.loop else "single scan")
    print(f"Mode: {mode}\n")

    args_kw = dict(webhook=args.webhook, tg_token=args.telegram_token,
                   tg_chat=tg_chat, extra_chats=extra_chats, strict=args.strict)

    if args.loop:
        # Self-chaining run: queue the successor immediately (it waits in the
        # concurrency group), then scan every --interval until --max-runtime.
        _dispatch_successor()
        deadline = time.time() + args.max_runtime
        last_dispatch = time.time()
        scans = 0
        cmd_cfg = {"symbols": symbols, "timeframes": timeframes, "rr": args.rr,
                   "admins": [x.strip() for x in
                              os.environ.get("TELEGRAM_ADMIN", "").split(",") if x.strip()],
                   "autojoin": os.environ.get("TELEGRAM_AUTOJOIN", "1") != "0"}
        while time.time() < deadline:
            started = time.time()
            try:
                scan_once(symbols, timeframes, args.rr, args.min_confluence, **args_kw)
                scans += 1
            except KeyboardInterrupt:
                print("\nStopped by user.")
                break
            except Exception as e:
                print(f"  (scan error: {e})", file=sys.stderr)
            # Keep a fresh successor queued in case this run dies early.
            if time.time() - last_dispatch >= args.dispatch_every:
                _dispatch_successor()
                last_dispatch = time.time()
            # Wait until the next scan, but poll Telegram every few seconds so
            # the bot stays responsive even when a scan is slow.
            wait = max(1, args.interval - (time.time() - started))
            slept = 0.0
            while slept < wait:
                chunk = min(10.0, wait - slept)
                time.sleep(chunk)
                slept += chunk
                if args.telegram_token:
                    try:
                        handle_commands(args.telegram_token, tg_chat, cmd_cfg)
                    except Exception:
                        pass
        print(f"Loop window finished after {scans} scans.")
        return

    scan_once(symbols, timeframes, args.rr, args.min_confluence, **args_kw)
    if args.watch:
        while True:
            time.sleep(args.interval)
            try:
                scan_once(symbols, timeframes, args.rr, args.min_confluence, **args_kw)
            except KeyboardInterrupt:
                print("\nStopped by user.")
                break
            except Exception as e:
                print(f"  (scan error: {e})", file=sys.stderr)


if __name__ == "__main__":
    main()
