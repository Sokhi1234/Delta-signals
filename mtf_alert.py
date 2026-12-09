"""
mtf_alert.py - multi-timeframe signal gate for Delta Exchange. Never places orders.

Priority (higher timeframe decides direction, lower timeframe times the entry):
    4H  -> direction   (market structure must be UPTREND for a BUY, DOWNTREND for a SELL)
    1H  -> confirmation (same requirement)
    15m -> trigger     (the engine's BUY or SELL signal on the last closed 15m candle)

A 15m trigger is alerted only if:
    1. 4H and 1H both agree with its direction, and
    2. its out-of-sample accuracy is at least --min-accuracy (the floor, default 70%)
       with at least --min-trades trades. At --strong-accuracy (default 90%) or above the
       alert is labelled STRONG. Between the floor and that level it is a plain SIGNAL.

Honest limit: accuracy is measured on past data. A high historical win rate does not
guarantee future results, and a high win rate with poor risk-reward can still lose money.
Read the printed trade count and the win rate together.

Setup (same folder: crypto_signal_engine.py, delta_client.py, signal_alert.py,
market_snapshot.py):
    pip install pandas numpy requests

Usage:
    python mtf_alert.py --symbol BTCUSD --capital 1000 --risk 1 --min-accuracy 70 --strong-accuracy 90 --watch 60
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import requests

from crypto_signal_engine import Config, backtest, latest_signal, prepare, trade_stats
from delta_client import DeltaAPIError, DeltaClient
from market_snapshot import trend_from_pivots
from signal_alert import MIN_CANDLES, RESOLUTION_SECONDS, build_alert, dispatch, parse_candles

HTF = ("4h", "1h")          # direction and confirmation, highest first
TRIGGER = "15m"             # entry trigger


def fetch_closed(client: DeltaClient, symbol: str, resolution: str, bars: int):
    end = int(time.time())
    start = end - bars * RESOLUTION_SECONDS[resolution]
    df = parse_candles(client.get_candles(symbol, resolution, start, end))
    df = df.iloc[:-1].reset_index(drop=True)          # closed candles only
    if len(df) < MIN_CANDLES:
        raise ValueError(f"{resolution}: only {len(df)} closed candles, need {MIN_CANDLES}+")
    return df


def short(trend: str) -> str:
    return trend.split(" (")[0]


def accuracy_gate(df_trigger, cfg: Config, min_trades: int, floor: float, strong: float) -> dict:
    """Out-of-sample win rate of the 15m signal logic: first 70% is past, last 30% is tested.
    tier: STRONG at or above `strong`, SIGNAL at or above `floor`, otherwise blocked."""
    trades, _ = backtest(df_trigger, cfg)
    split = int(len(df_trigger) * 0.7)
    oos = [t for t in trades if t.entry_idx >= split]
    stats = trade_stats(oos)
    n = len(oos)
    wr = 100.0 * sum(t.pnl > 0 for t in oos) / n if n else 0.0   # unrounded, for the threshold test
    passed = n >= min_trades and wr >= floor
    tier = (("STRONG" if wr >= strong else "SIGNAL") if passed else None)
    return {"passed": passed, "tier": tier, "trades": n, "win_rate": wr, "stats": stats}


def check_once(client: DeltaClient, args, cfg: Config, last_key=None):
    frames = {res: fetch_closed(client, args.symbol, res, args.bars) for res in HTF}
    frames[TRIGGER] = fetch_closed(client, args.symbol, TRIGGER, args.history)

    trig = frames[TRIGGER]
    key = tuple(float(x) for x in trig.iloc[-1][["open", "high", "low", "close"]])
    if key == last_key:                                # this 15m candle was already checked
        return key

    trends = {res: trend_from_pivots(prepare(frames[res], cfg), cfg) for res in HTF}
    header = "Priority: 4H > 1H > 15m | " + " | ".join(f"{r.upper()} {short(trends[r])}" for r in HTF)

    sig = latest_signal(trig, cfg)
    if sig is None:
        if last_key is None:
            print(f"{header}\nNo 15m trigger on the last closed candle.")
        return key

    side = "BUY" if sig["side"] == 1 else "SELL"
    want = "UPTREND" if sig["side"] == 1 else "DOWNTREND"

    blockers = [f"{r.upper()} is {short(trends[r])}" for r in HTF if not trends[r].startswith(want)]
    if blockers:
        print(f"{header}\n15m {side} trigger blocked, higher timeframes do not agree: "
              + ", ".join(blockers))
        return key

    gate = accuracy_gate(trig, cfg, args.min_trades, args.min_accuracy, args.strong_accuracy)
    if not gate["passed"]:
        n, wr = gate["trades"], gate["win_rate"]
        print(f"{header}\n15m {side} trigger blocked by accuracy: "
              f"{wr:.1f}% over {n} out-of-sample trades "
              f"(need {args.min_accuracy:g}% and {args.min_trades}+ trades)")
        return key

    alert_args = SimpleNamespace(symbol=args.symbol, resolution=TRIGGER,
                                 capital=args.capital, risk=args.risk)
    product = client.get_product(args.symbol)
    text = (f"{header}\n"
            f"Accuracy: 15m out-of-sample {gate['win_rate']:.1f}% over {gate['trades']} trades "
            f"-> {gate['tier']}\n\n"
            + build_alert(sig, product, alert_args, strong=gate["tier"] == "STRONG"))
    dispatch(text, args)
    return key


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-timeframe gated alerts (4H > 1H > 15m, no orders)")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--capital", type=float, required=True,
                    help="account size, in the product's quote currency")
    ap.add_argument("--risk", type=float, default=1.0, help="percent of capital risked per trade")
    ap.add_argument("--min-score", type=int, default=4, help="engine confluence score 2-5")
    ap.add_argument("--min-accuracy", type=float, default=70.0,
                    help="floor: out-of-sample win rate needed to alert at all, in percent")
    ap.add_argument("--strong-accuracy", type=float, default=90.0,
                    help="out-of-sample win rate that makes a signal STRONG, in percent")
    ap.add_argument("--min-trades", type=int, default=30,
                    help="minimum out-of-sample trades before the accuracy is trusted")
    ap.add_argument("--bars", type=int, default=500, help="candles for 4H and 1H structure")
    ap.add_argument("--history", type=int, default=2000, help="15m candles for the accuracy test")
    ap.add_argument("--telegram", action="store_true", help="also send alerts to Telegram")
    ap.add_argument("--log", default="", help="append alerts to this file")
    ap.add_argument("--env", default="prod", choices=["prod", "testnet"])
    ap.add_argument("--watch", type=int, default=0, help="re-check every N seconds")
    args = ap.parse_args()

    if not 2 <= args.min_score <= 5:
        ap.error("--min-score must be between 2 and 5")
    if not 0 <= args.min_accuracy <= args.strong_accuracy <= 100:
        ap.error("accuracy levels must satisfy 0 <= --min-accuracy <= --strong-accuracy <= 100")

    cfg = Config(min_score=args.min_score)
    client = DeltaClient(api_key="", api_secret="", env=args.env)   # public endpoints only
    last_key = None
    try:
        while True:
            try:
                last_key = check_once(client, args, cfg, last_key)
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
