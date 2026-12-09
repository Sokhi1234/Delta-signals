"""
signal_alert.py - Delta Exchange STRONG bullish / bearish alerts. Never places orders.

Reads public candle data (no API key needed), runs the signal engine on the last
closed candle, and alerts only when the confluence score reaches --min-score.

Alert channels:
  - console (with a bell)
  - log file       (--log alerts.log)
  - Telegram       (--telegram; set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)

Setup (same folder: crypto_signal_engine.py, delta_client.py, signal_alert.py):
    pip install pandas numpy requests

Usage:
    python signal_alert.py --symbol BTCUSD --resolution 1h --capital 1000 --risk 1 --watch 60
    python signal_alert.py --symbol BTCUSD --resolution 15m --capital 1000 --min-score 5 --telegram --watch 60
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import time
from decimal import ROUND_DOWN, ROUND_UP, Decimal

import pandas as pd
import requests

from crypto_signal_engine import Config, latest_signal
from delta_client import DeltaAPIError, DeltaClient

RESOLUTION_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400,
}
MIN_CANDLES = 250         # zone lookback (200) plus warm-up
DEFAULT_MIN_SCORE = 4     # score is out of 5: 4 = strong, 5 = very strong


def parse_candles(raw) -> pd.DataFrame:
    """Accept a list of candle dicts, a dict of parallel arrays (t, o, h, l, c),
    or either of those wrapped under 'candles'."""
    if isinstance(raw, dict) and "candles" in raw:
        raw = raw["candles"]

    if isinstance(raw, dict) and all(k in raw for k in ("o", "h", "l", "c")):
        cols = {"open": raw["o"], "high": raw["h"], "low": raw["l"], "close": raw["c"]}
        if "t" in raw:
            cols["time"] = raw["t"]
        df = pd.DataFrame(cols)
    elif isinstance(raw, list) and raw and isinstance(raw[0], dict):
        df = pd.DataFrame(raw)
        df.columns = [c.lower() for c in df.columns]
    else:
        raise ValueError(f"Unexpected candle format: {str(raw)[:300]}")

    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"Candle data is missing {sorted(missing)}: {str(raw)[:300]}")
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    if "time" in df.columns:
        df = df.sort_values("time")
    return df.reset_index(drop=True)


def tick_round(price: float, tick: str, up: bool) -> float:
    """Round to the tick size. up=True for short-side levels keeps stops and
    targets on the safe side of the price."""
    t = Decimal(tick)
    steps = (Decimal(str(price)) / t).to_integral_value(rounding=ROUND_UP if up else ROUND_DOWN)
    return float(steps * t)


def position_size(capital: float, risk_pct: float, entry: float, stop: float,
                  contract_value: float) -> dict:
    """Whole contracts so that a stop-out loses about risk_pct of capital.
    Formula for vanilla contracts (quoted and settled in one currency, e.g. BTCUSD)."""
    per_unit = abs(entry - stop)
    if per_unit <= 0:
        raise ValueError("entry and stop are equal; cannot size the position")
    risk_amount = capital * risk_pct / 100
    base_qty = risk_amount / per_unit               # base asset units, e.g. BTC
    contracts = int(base_qty / contract_value)      # round down to whole contracts
    qty = contracts * contract_value
    return {
        "contracts": contracts,
        "qty": qty,
        "notional": qty * entry,
        "max_loss": qty * per_unit,
        "risk_amount": risk_amount,
    }


def build_alert(sig: dict, product: dict, args, strong: bool = True) -> str:
    bullish = sig["side"] == 1
    up = not bullish
    tick = product["tick_size"]
    cv = float(product["contract_value"])
    quote = product.get("quoting_asset", {}).get("symbol", "")
    unit = product.get("contract_unit_currency", "")

    entry = sig["price"]
    stop = tick_round(sig["stop"], tick, up)
    target = tick_round(sig["target"], tick, up)
    zone_low, zone_high, zone_kind = sig["zone"]
    rr = abs(target - entry) / abs(entry - stop)

    title = ("STRONG " if strong else "") + ("BULLISH (BUY)" if bullish else "BEARISH (SELL)")
    lines = [
        f"{title} | {args.symbol} {args.resolution} | score {sig['score']}/5",
        f"Zone            : {zone_kind} {zone_low:,.2f} - {zone_high:,.2f}",
        f"Entry reference : {entry:,.2f} (last close)",
        f"Stop loss       : {stop:,.2f}",
        f"Target          : {target:,.2f} (R:R {rr:.2f})",
    ]
    size = position_size(args.capital, args.risk, entry, stop, cv)
    if size["contracts"] == 0:
        lines.append("Position        : 0 contracts (stop too far for this capital and risk %)")
    else:
        lines.append(f"Position        : {size['contracts']} contracts = {size['qty']:g} {unit}")
        lines.append(f"Max loss at stop: {size['max_loss']:,.2f} {quote} "
                     f"(budget {size['risk_amount']:,.2f})")
        exposure = size["notional"] / args.capital
        if exposure > 1:
            lines.append(f"Exposure        : {exposure:.2f}x of capital (needs leverage)")
    return "\n".join(lines)


def send_telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram not configured: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=10)
        if not resp.ok:
            print("Telegram error:", resp.status_code, resp.text[:200])
    except requests.RequestException as e:
        print("Telegram error:", e)


def dispatch(text: str, args) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    full = f"[{stamp}]\n{text}"
    print(f"\a\n{full}\n")
    if args.log:
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(full + "\n\n")
    if args.telegram:
        send_telegram(full)


def check_once(client: DeltaClient, args, cfg: Config, last_key=None):
    product = client.get_product(args.symbol)
    if product.get("notional_type") != "vanilla":
        print(f"WARNING: {args.symbol} is '{product.get('notional_type')}'. "
              "The sizing formula assumes vanilla contracts, so check the size by hand.")

    end = int(time.time())
    start = end - args.bars * RESOLUTION_SECONDS[args.resolution]
    df = parse_candles(client.get_candles(args.symbol, args.resolution, start, end))
    df = df.iloc[:-1].reset_index(drop=True)          # drop the candle still forming
    if len(df) < MIN_CANDLES:
        raise SystemExit(f"Only {len(df)} closed candles. Increase --bars (need {MIN_CANDLES}+).")

    key = tuple(float(x) for x in df.iloc[-1][["open", "high", "low", "close"]])
    if key == last_key:                               # this candle was already checked
        return key

    sig = latest_signal(df, cfg)
    if sig is not None and args.side != "both":
        wanted = 1 if args.side == "bull" else -1
        if sig["side"] != wanted:
            sig = None

    if sig is not None:
        dispatch(build_alert(sig, product, args), args)
    elif last_key is None:
        print(f"No strong signal (side: {args.side}) on the last closed candle. "
              f"Last close: {df['close'].iloc[-1]:,.2f}")
    return key


def main() -> None:
    ap = argparse.ArgumentParser(description="Delta Exchange strong BUY/SELL alerts (no orders)")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--resolution", default="1h", choices=list(RESOLUTION_SECONDS))
    ap.add_argument("--bars", type=int, default=500, help="candles of history to load")
    ap.add_argument("--capital", type=float, required=True,
                    help="account size, in the product's quote currency")
    ap.add_argument("--risk", type=float, default=1.0, help="percent of capital risked per trade")
    ap.add_argument("--min-score", type=int, default=DEFAULT_MIN_SCORE,
                    help="confluence score 2-5 needed to alert (default 4 = strong)")
    ap.add_argument("--side", default="both", choices=["both", "bull", "bear"],
                    help="alert on bullish, bearish, or both")
    ap.add_argument("--telegram", action="store_true", help="also send alerts to Telegram")
    ap.add_argument("--log", default="", help="append alerts to this file")
    ap.add_argument("--env", default="prod", choices=["prod", "testnet"],
                    help="market data source; no API key is needed")
    ap.add_argument("--watch", type=int, default=0,
                    help="re-check every N seconds; an alert fires once per new candle")
    args = ap.parse_args()

    if not 2 <= args.min_score <= 5:
        ap.error("--min-score must be between 2 and 5")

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
