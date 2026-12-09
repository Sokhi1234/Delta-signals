import datetime as dt
import numpy as np
import pandas as pd
from delta_client import DeltaClient
from signal_alert import parse_candles

client = DeltaClient(api_key="", api_secret="", env="prod")

def fetch_df(symbol, res, limit=300):
    raw = client.get_candles(symbol, res, 0, 0) if False else None
    sec_map = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    step = sec_map[res]
    import time
    end = int(time.time())
    df = parse_candles(client.get_candles(symbol, res, end - limit * step, end))
    return df.iloc[:-1].reset_index(drop=True)  # শুধু ক্লোজ হওয়া ক্যান্ডেল

def detect_swings(df, left=3, right=3):
    highs, lows = [], []
    for i in range(left, len(df) - right):
        if df["high"].iloc[i] == df["high"].iloc[i - left : i + right + 1].max():
            highs.append((i, float(df["high"].iloc[i])))
        if df["low"].iloc[i] == df["low"].iloc[i - left : i + right + 1].min():
            lows.append((i, float(df["low"].iloc[i])))
    return highs, lows

def get_trend(df):
    highs, lows = detect_swings(df, 3, 3)
    if len(highs) < 2 or len(lows) < 2:
        return "SIDEWAYS", None, None
    last_sh, prev_sh = highs[-1][1], highs[-2][1]
    last_sl, prev_sl = lows[-1][1], lows[-2][1]
    if last_sh > prev_sh and last_sl > prev_sl:
        return "UPTREND", last_sh, last_sl
    if last_sh < prev_sh and last_sl < prev_sl:
        return "DOWNTREND", last_sh, last_sl
    return "SIDEWAYS", last_sh, last_sl

def find_order_blocks(df, lookback=40):
    bull_obs, bear_obs = [], []
    sub = df.iloc[-lookback:].reset_index(drop=True)
    for i in range(1, len(sub) - 2):
        c0, c1, c2 = sub.iloc[i], sub.iloc[i + 1], sub.iloc[i + 2]
        body0 = abs(c0["close"] - c0["open"])
        move_up = c2["close"] - c0["high"]
        move_dn = c0["low"] - c2["close"]
        # Bullish OB: লাল ক্যান্ডেলের পর শক্তিশালী বুলিশ মুভ
        if c0["close"] < c0["open"] and move_up > body0 * 1.8:
            bull_obs.append((float(c0["low"]), float(c0["high"])))
        # Bearish OB: সবুজ ক্যান্ডেলের পর শক্তিশালী বিয়ারিশ মুভ
        if c0["close"] > c0["open"] and move_dn > body0 * 1.8:
            bear_obs.append((float(c0["low"]), float(c0["high"])))
    return bull_obs[-2:], bear_obs[-2:]

def find_fvgs(df, lookback=30):
    bull_fvg, bear_fvg = [], []
    sub = df.iloc[-lookback:].reset_index(drop=True)
    for i in range(2, len(sub)):
        c0, c2 = sub.iloc[i - 2], sub.iloc[i]
        # Bullish FVG: 1st candle high < 3rd candle low
        if c2["low"] > c0["high"]:
            bull_fvg.append((float(c0["high"]), float(c2["low"])))
        # Bearish FVG: 1st candle low > 3rd candle high
        if c2["high"] < c0["low"]:
            bear_fvg.append((float(c2["high"]), float(c0["low"])))
    return bull_fvg[-2:], bear_fvg[-2:]

def candle_pattern(df):
    c1, c2 = df.iloc[-2], df.iloc[-1]
    body1 = abs(c1["close"] - c1["open"])
    body2 = abs(c2["close"] - c2["open"])
    rng2 = c2["high"] - c2["low"]
    if rng2 == 0:
        return "NONE"
    lower_wick = min(c2["open"], c2["close"]) - c2["low"]
    upper_wick = c2["high"] - max(c2["open"], c2["close"])

    # Bullish Engulfing বা Hammer/Pin Bar
    if c2["close"] > c2["open"]:
        if c1["close"] < c1["open"] and c2["close"] > c1["open"] and c2["open"] <= c1["close"]:
            return "BULLISH ENGULFING"
        if lower_wick > body2 * 2 and upper_wick < body2 * 0.5:
            return "BULLISH PIN BAR"

    # Bearish Engulfing বা Shooting Star
    if c2["close"] < c2["open"]:
        if c1["close"] > c1["open"] and c2["close"] < c1["open"] and c2["open"] >= c1["close"]:
            return "BEARISH ENGULFING"
        if upper_wick > body2 * 2 and lower_wick < body2 * 0.5:
            return "BEARISH PIN BAR"
    return "NONE"

def analyze_smc_swing(symbol="BTCUSD", capital=1000.0, risk_pct=1.0):
    price = float(client.get_ticker(symbol)["mark_price"])
    df_4h = fetch_df(symbol, "4h", 150)
    df_1h = fetch_df(symbol, "1h", 200)
    df_15m = fetch_df(symbol, "15m", 200)

    t_4h, sh_4h, sl_4h = get_trend(df_4h)
    t_1h, sh_1h, sl_1h = get_trend(df_1h)
    _, sh_15m, sl_15m = get_trend(df_15m)

    bull_obs, bear_obs = find_order_blocks(df_15m)
    bull_fvgs, bear_fvgs = find_fvgs(df_15m)
    pat = candle_pattern(df_15m)
    last_close = float(df_15m["close"].iloc[-1])
    last_low = float(df_15m["low"].iloc[-1])
    last_high = float(df_15m["high"].iloc[-1])

    # Support & Resistance (1H Swing High/Low ভিত্তিক)
    support = sl_1h or float(df_1h["low"].iloc[-30:].min())
    resistance = sh_1h or float(df_1h["high"].iloc[-30:].max())

    in_bull_ob = any(lo * 0.998 <= last_low <= hi * 1.002 for lo, hi in bull_obs)
    in_bear_ob = any(lo * 0.998 <= last_high <= hi * 1.002 for lo, hi in bear_obs)
    in_bull_fvg = any(lo * 0.998 <= last_low <= hi * 1.002 for lo, hi in bull_fvgs)
    in_bear_fvg = any(lo * 0.998 <= last_high <= hi * 1.002 for lo, hi in bear_fvgs)
    near_sup = abs(last_low - support) / price <= 0.004
    near_res = abs(last_high - resistance) / price <= 0.004

    reasons = []
    signal_text = None
    side = None

    # BUY সেটআপ চেক (4H & 1H Uptrend + 15m Zone + Bullish Pattern)
    if t_4h == "UPTREND" and t_1h == "UPTREND":
        if in_bull_ob: reasons.append("Bullish Order Block")
        if in_bull_fvg: reasons.append("Bullish FVG")
        if near_sup: reasons.append("1H Support Zone")
        if reasons and pat.startswith("BULLISH"):
            side = "BUY"
            sl = min(last_low, sl_15m or last_low) * 0.9985
            risk_per_unit = max(last_close - sl, price * 0.002)
            tp1 = last_close + risk_per_unit * 2.0
            tp2 = last_close + risk_per_unit * 3.0
            qty = (capital * (risk_pct / 100.0)) / risk_per_unit
            signal_text = (
                f"🟢 SMC SWING BUY ({symbol} - 15m Entry)\n"
                f"Confluence: 4H & 1H UPTREND + {', '.join(reasons)} + {pat}\n"
                f"Entry: ${last_close:,.2f}\n"
                f"Stop Loss: ${sl:,.2f}\n"
                f"Target 1 (1:2): ${tp1:,.2f}\n"
                f"Target 2 (1:3): ${tp2:,.2f}\n"
                f"Suggested Size ({risk_pct}% risk): {qty:.4f} {symbol.replace('USD','')}"
            )

    # SELL সেটআপ চেক (4H & 1H Downtrend + 15m Zone + Bearish Pattern)
    elif t_4h == "DOWNTREND" and t_1h == "DOWNTREND":
        if in_bear_ob: reasons.append("Bearish Order Block")
        if in_bear_fvg: reasons.append("Bearish FVG")
        if near_res: reasons.append("1H Resistance Zone")
        if reasons and pat.startswith("BEARISH"):
            side = "SELL"
            sl = max(last_high, sh_15m or last_high) * 1.0015
            risk_per_unit = max(sl - last_close, price * 0.002)
            tp1 = last_close - risk_per_unit * 2.0
            tp2 = last_close - risk_per_unit * 3.0
            qty = (capital * (risk_pct / 100.0)) / risk_per_unit
            signal_text = (
                f"🔴 SMC SWING SELL ({symbol} - 15m Entry)\n"
                f"Confluence: 4H & 1H DOWNTREND + {', '.join(reasons)} + {pat}\n"
                f"Entry: ${last_close:,.2f}\n"
                f"Stop Loss: ${sl:,.2f}\n"
                f"Target 1 (1:2): ${tp1:,.2f}\n"
                f"Target 2 (1:3): ${tp2:,.2f}\n"
                f"Suggested Size ({risk_pct}% risk): {qty:.4f} {symbol.replace('USD','')}"
            )

    status_msg = (
        f"4H Trend: {t_4h} | 1H Trend: {t_1h}\n"
        f"1H Support: ${support:,.2f} | Resistance: ${resistance:,.2f}\n"
        f"15m Active Bull OBs: {len(bull_obs)} | Bear OBs: {len(bear_obs)}\n"
        f"15m Active Bull FVGs: {len(bull_fvgs)} | Bear FVGs: {len(bear_fvgs)}\n"
        f"Last 15m Candle Pattern: {pat}\n"
        f"Status: {'ACTIVE SIGNAL' if signal_text else 'Waiting for 15m OB/FVG + Pattern confluence...'}"
    )

    return {
        "symbol": symbol,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "price": price,
        "signal": {"side": side, "text": signal_text} if signal_text else None,
        "summary": status_msg,
    }
