"""
market_snapshot.py - live market analysis for Delta Exchange. Never places orders.

For each timeframe it reports:
  - market structure (uptrend / downtrend / range) from confirmed swing points
  - nearest support and resistance zones, with distance from the live price
  - active order blocks and fair value gaps near the price
  - the reversal candle on the last closed candle
  - the engine signal, if any
  - a rule-based bias (BULLISH / BEARISH / NEUTRAL) and the points behind it

The live price comes from the ticker. Candle analysis uses closed candles only.
This is a rule-based summary, not a prediction.

Setup (same folder: crypto_signal_engine.py, delta_client.py, signal_alert.py):
    pip install pandas numpy requests

Usage:
    python market_snapshot.py --symbol BTCUSD --resolutions 15m,1h,4h
    python market_snapshot.py --symbol BTCUSD --resolutions 1h --watch 30
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import requests

from crypto_signal_engine import Config, SignalEngine, prepare, reversal
from delta_client import DeltaAPIError, DeltaClient
from signal_alert import MIN_CANDLES, RESOLUTION_SECONDS, parse_candles

NEAR_PCT = 3.0          # order blocks and FVGs within this % of price count as near
ZONE_NEAR_PCT = 1.0     # price this close to a zone counts toward the bias


def pct(level: float, price: float) -> float:
    return (level - price) / price * 100


def live_price(client: DeltaClient, symbol: str):
    t = client.get_ticker(symbol)
    mark = float(t.get("mark_price") or t["close"])
    spot = float(t.get("spot_price") or mark)
    return mark, spot


def _distinct_pivots(flags, last_known: int, min_gap: int) -> list:
    """Swing flags on adjacent bars with equal prices are one swing, so keep the first."""
    out = []
    for p in range(last_known + 1):
        if flags.iat[p] and (not out or p - out[-1] > min_gap):
            out.append(p)
    return out


def trend_from_pivots(d, cfg: Config) -> str:
    last_known = len(d) - 1 - cfg.swing_right        # pivots confirmed by the last closed candle
    highs = _distinct_pivots(d["swing_high"], last_known, cfg.swing_left)
    lows = _distinct_pivots(d["swing_low"], last_known, cfg.swing_left)
    if len(highs) < 3 or len(lows) < 3:
        return "unclear (not enough swings)"
    h = [d["high"].iat[p] for p in highs[-3:]]
    l = [d["low"].iat[p] for p in lows[-3:]]
    # Three pivots in a row must agree; two pivots are too noisy to call a trend.
    if h[0] < h[1] < h[2] and l[0] < l[1] < l[2]:
        return "UPTREND (higher highs, higher lows over last 3 swings)"
    if h[0] > h[1] > h[2] and l[0] > l[1] > l[2]:
        return "DOWNTREND (lower highs, lower lows over last 3 swings)"
    return "RANGE / mixed structure"


def analyze_timeframe(client: DeltaClient, symbol: str, resolution: str, bars: int,
                      cfg: Config, price: float) -> dict:
    end = int(time.time())
    start = end - bars * RESOLUTION_SECONDS[resolution]
    df = parse_candles(client.get_candles(symbol, resolution, start, end))
    df = df.iloc[:-1].reset_index(drop=True)          # closed candles only
    if len(df) < MIN_CANDLES:
        raise ValueError(f"{resolution}: only {len(df)} closed candles, need {MIN_CANDLES}+")

    d = prepare(df, cfg)
    eng = SignalEngine(d, cfg)
    sig = None
    for i in range(len(d)):
        sig = eng.update(i)                           # sig is for the last closed candle
    i = len(d) - 1
    last = eng.recs[i]

    # zones: _zones is the engine's own zone builder, using only confirmed pivots
    zones = eng._zones(i, last["atr"], price)
    below = [z for z in zones if z.high < price]
    above = [z for z in zones if z.low > price]
    inside = [z for z in zones if z.low <= price <= z.high]
    support = max(below, key=lambda z: z.high) if below else None
    resistance = min(above, key=lambda z: z.low) if above else None

    def near(items):
        return [it for it in items if abs(pct((it["low"] + it["high"]) / 2, price)) <= NEAR_PCT]

    obs = near(eng.obs)
    fvgs = near(eng.fvgs)

    rv = reversal(last, eng.recs[i - 1])
    rv_text = {1: "bullish reversal candle", -1: "bearish reversal candle", 0: "none"}[rv]

    trend = trend_from_pivots(d, cfg)
    points, notes = 0, []
    if trend.startswith("UPTREND"):
        points += 1; notes.append("uptrend")
    elif trend.startswith("DOWNTREND"):
        points -= 1; notes.append("downtrend")
    if support and abs(pct(support.high, price)) <= ZONE_NEAR_PCT:
        points += 1; notes.append("price at support")
    if resistance and abs(pct(resistance.low, price)) <= ZONE_NEAR_PCT:
        points -= 1; notes.append("price at resistance")
    if rv:
        points += rv; notes.append(rv_text)
    if sig:
        points += 2 * sig["side"]; notes.append("engine signal")
    bias = "BULLISH" if points >= 2 else "BEARISH" if points <= -2 else "NEUTRAL"

    return {
        "trend": trend, "support": support, "resistance": resistance, "inside": inside,
        "rv_text": rv_text, "obs": obs, "fvgs": fvgs, "sig": sig,
        "bias": bias, "points": points, "notes": notes,
    }


def fmt_zone(z, price: float) -> str:
    if z is None:
        return "none"
    mid = (z.low + z.high) / 2
    return f"{z.low:,.2f} - {z.high:,.2f} ({pct(mid, price):+.2f}%, {z.touches} touches)"


def print_timeframe(res: str, r: dict, price: float) -> None:
    print(f"\n[{res}]")
    print(f"  Structure       : {r['trend']}")
    print(f"  Support zone    : {fmt_zone(r['support'], price)}")
    print(f"  Resistance zone : {fmt_zone(r['resistance'], price)}")
    for z in r["inside"]:
        print(f"  Price inside    : {z.kind} {z.low:,.2f} - {z.high:,.2f}")
    print(f"  Last closed     : {r['rv_text']}")
    for ob in r["obs"]:
        kind = "demand" if ob["side"] == 1 else "supply"
        print(f"  Order block     : {kind} {ob['low']:,.2f} - {ob['high']:,.2f}")
    for f in r["fvgs"]:
        kind = "bullish" if f["side"] == 1 else "bearish"
        print(f"  Fair value gap  : {kind} {f['low']:,.2f} - {f['high']:,.2f}")
    if r["sig"]:
        side = "BUY" if r["sig"]["side"] == 1 else "SELL"
        print(f"  Signal          : {side} (score {r['sig']['score']}/5)")
    else:
        print("  Signal          : none on the last closed candle")
    reasons = ", ".join(r["notes"]) or "no clear points"
    print(f"  Bias            : {r['bias']} (points {r['points']:+d}: {reasons})")


def print_summary(results: dict) -> None:
    biases = {r["bias"] for r in results.values()}
    if len(biases) == 1:
        print(f"\nSummary: all timeframes agree -> {biases.pop()}")
    else:
        print("\nSummary: timeframes disagree -> wait for alignment before acting")


def snapshot(client: DeltaClient, args, cfg: Config) -> None:
    price, spot = live_price(client, args.symbol)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n=== {args.symbol} live analysis | {now} ===")
    print(f"Live price (mark): {price:,.2f}   spot: {spot:,.2f}")

    results = {}
    for res in args.resolutions:
        try:
            results[res] = analyze_timeframe(client, args.symbol, res, args.bars, cfg, price)
        except (requests.RequestException, DeltaAPIError, ValueError) as e:
            print(f"\n[{res}] unavailable: {e}")
    for res, r in results.items():
        print_timeframe(res, r, price)
    if results:
        print_summary(results)
    print("\nRule-based summary, not a prediction. You decide the trades.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Delta Exchange live market analysis (no orders)")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--resolutions", default="1h", help="comma-separated, e.g. 15m,1h,4h")
    ap.add_argument("--bars", type=int, default=500, help="candles of history per timeframe")
    ap.add_argument("--env", default="prod", choices=["prod", "testnet"])
    ap.add_argument("--watch", type=int, default=0, help="refresh every N seconds")
    args = ap.parse_args()

    args.resolutions = [r.strip() for r in args.resolutions.split(",") if r.strip()]
    bad = [r for r in args.resolutions if r not in RESOLUTION_SECONDS]
    if bad:
        ap.error(f"unknown resolution(s): {bad}. Choose from {list(RESOLUTION_SECONDS)}")

    cfg = Config()
    client = DeltaClient(api_key="", api_secret="", env=args.env)   # public endpoints only
    try:
        while True:
            try:
                snapshot(client, args, cfg)
            except (requests.RequestException, DeltaAPIError, ValueError) as e:
                if args.watch <= 0:
                    raise
                print(f"Fetch error, retrying in {args.watch}s: {e}")
            if args.watch <= 0:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
