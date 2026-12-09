"""
crypto_signal_engine.py

Rule-based crypto signal engine and backtester (research tool).

Every decision uses only candles that are already closed, so the backtest
does not look ahead. Live order execution is intentionally NOT included:
test on historical data, then paper trade, before risking real money.

Requirements:
    pip install pandas numpy ccxt

Usage:
    python crypto_signal_engine.py --exchange binance --symbol BTC/USDT --timeframe 1h
    python crypto_signal_engine.py --csv my_candles.csv
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Configuration. Tune on the in-sample part of the data only, and judge the
# result on the out-of-sample part.
# ----------------------------------------------------------------------------
@dataclass
class Config:
    # Swing points
    swing_left: int = 3
    swing_right: int = 3            # confirmation delay, prevents repainting
    atr_len: int = 14

    # Support / resistance zones
    zone_lookback: int = 200
    zone_tol_atr: float = 0.5       # cluster swing levels within this x ATR
    zone_min_touches: int = 2

    # Order blocks
    ob_disp_atr: float = 1.2        # displacement body size, in ATR units
    ob_lookback: int = 5
    ob_max_age: int = 100

    # Fair value gaps
    fvg_min_atr: float = 0.1
    fvg_max_age: int = 60

    # Signal and trade management
    min_score: int = 3             # confluence score needed (max 5)
    stop_buffer_atr: float = 0.2
    rr: float = 2.0                # target distance = rr x risk

    # Backtest
    initial_capital: float = 10_000.0
    risk_pct: float = 1.0          # % of equity risked per trade
    fee_rate: float = 0.001        # per side, check your exchange's fee tier
    slippage: float = 0.0005       # per fill


@dataclass
class Zone:
    low: float
    high: float
    kind: str                      # "support" or "resistance"
    touches: int


@dataclass
class Trade:
    side: int                      # +1 long, -1 short
    entry_idx: int
    entry: float
    stop: float
    target: float
    qty: float
    risk_cash: float
    exit_idx: int = -1
    exit: float = 0.0
    pnl: float = 0.0
    reason: str = ""


def overlaps(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
    return lo1 <= hi2 and hi1 >= lo2


# ----------------------------------------------------------------------------
# Candle features
# ----------------------------------------------------------------------------
def prepare(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = df[["open", "high", "low", "close"]].copy().reset_index(drop=True)
    d["body"] = (d["close"] - d["open"]).abs()
    d["range"] = d["high"] - d["low"]
    d["upper"] = d["high"] - d[["open", "close"]].max(axis=1)
    d["lower"] = d[["open", "close"]].min(axis=1) - d["low"]
    d["bull"] = d["close"] > d["open"]
    d["bear"] = d["close"] < d["open"]

    prev_close = d["close"].shift(1)
    true_range = pd.concat(
        [d["high"] - d["low"], (d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    d["atr"] = true_range.rolling(cfg.atr_len).mean()   # past bars only

    # A pivot at bar p is only known at bar p + swing_right.
    L, R = cfg.swing_left, cfg.swing_right
    hi, lo = d["high"].to_numpy(), d["low"].to_numpy()
    n = len(d)
    sh = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    for p in range(L, n - R):
        if hi[p] == hi[p - L:p + R + 1].max():
            sh[p] = True
        if lo[p] == lo[p - L:p + R + 1].min():
            sl[p] = True
    d["swing_high"] = sh
    d["swing_low"] = sl
    return d


def reversal(r: dict, p: dict) -> int:
    """+1 bullish reversal candle, -1 bearish reversal candle, 0 none."""
    rng = r["range"]
    if rng <= 0:
        return 0
    body = max(r["body"], 1e-12)
    # Hammer / bullish pin bar
    if r["lower"] > r["upper"] and r["lower"] >= 2 * body and r["lower"] >= 0.6 * rng:
        return 1
    # Shooting star / bearish pin bar
    if r["upper"] > r["lower"] and r["upper"] >= 2 * body and r["upper"] >= 0.6 * rng:
        return -1
    # Bullish engulfing
    if r["bull"] and p["bear"] and r["open"] <= p["close"] and r["close"] >= p["open"] and r["body"] > p["body"]:
        return 1
    # Bearish engulfing
    if r["bear"] and p["bull"] and r["open"] >= p["close"] and r["close"] <= p["open"] and r["body"] > p["body"]:
        return -1
    return 0


# ----------------------------------------------------------------------------
# Causal signal engine: call update(i) once per closed candle, in order
# ----------------------------------------------------------------------------
class SignalEngine:
    def __init__(self, d: pd.DataFrame, cfg: Config):
        self.cfg = cfg
        self.recs = d.to_dict("records")
        self.hi = d["high"].to_numpy()
        self.lo = d["low"].to_numpy()
        self.sh = d["swing_high"].to_numpy()
        self.sl = d["swing_low"].to_numpy()
        self.obs: List[dict] = []
        self.fvgs: List[dict] = []
        self.last_sh: Optional[float] = None
        self.last_sl: Optional[float] = None

    def update(self, i: int) -> Optional[dict]:
        cfg, r = self.cfg, self.recs[i]

        # 1) Pivot that became confirmed on this bar
        p = i - cfg.swing_right
        if p >= 0:
            if self.sh[p]:
                self.last_sh = self.hi[p]
            if self.sl[p]:
                self.last_sl = self.lo[p]

        atr = r["atr"]
        if not atr > 0:               # still warming up
            return None

        # 2) Drop order blocks and FVGs that are mitigated or too old
        self.obs = [
            o for o in self.obs
            if i - o["created"] <= cfg.ob_max_age
            and (r["close"] >= o["low"] if o["side"] == 1 else r["close"] <= o["high"])
        ]
        self.fvgs = [
            f for f in self.fvgs
            if i - f["created"] <= cfg.fvg_max_age
            and (r["close"] >= f["low"] if f["side"] == 1 else r["close"] <= f["high"])
        ]

        # 3) Order block: a displacement candle that breaks the last confirmed swing
        if r["body"] >= cfg.ob_disp_atr * atr:
            if self.last_sh is not None and r["bull"] and r["close"] > self.last_sh:
                j = self._find_candle(i, want_bear=True)
                if j is not None:
                    rec = self.recs[j]
                    self.obs.append({"side": 1, "low": rec["low"], "high": rec["high"], "created": i})
                self.last_sh = None
            elif self.last_sl is not None and r["bear"] and r["close"] < self.last_sl:
                j = self._find_candle(i, want_bear=False)
                if j is not None:
                    rec = self.recs[j]
                    self.obs.append({"side": -1, "low": rec["low"], "high": rec["high"], "created": i})
                self.last_sl = None

        # 4) Fair value gaps: three-candle imbalance (candle i-1 is the impulse)
        if i >= 2:
            a = self.recs[i - 2]
            if r["low"] > a["high"] and r["low"] - a["high"] >= cfg.fvg_min_atr * atr:
                self.fvgs.append({"side": 1, "low": a["high"], "high": r["low"], "created": i})
            if r["high"] < a["low"] and a["low"] - r["high"] >= cfg.fvg_min_atr * atr:
                self.fvgs.append({"side": -1, "low": r["high"], "high": a["low"], "created": i})

        # 5) Signal on the closed candle i
        return self._signal(i, r, atr)

    def _find_candle(self, i: int, want_bear: bool) -> Optional[int]:
        for j in range(i - 1, max(-1, i - 1 - self.cfg.ob_lookback), -1):
            rec = self.recs[j]
            if (want_bear and rec["bear"]) or (not want_bear and rec["bull"]):
                return j
        return None

    def _zones(self, i: int, atr: float, close: float) -> List[Zone]:
        cfg = self.cfg
        end = i - cfg.swing_right                 # newest pivot confirmed by bar i
        start = max(0, i - cfg.zone_lookback)
        levels: List[float] = []
        for p in range(start, end + 1):
            if self.sh[p]:
                levels.append(self.hi[p])
            if self.sl[p]:
                levels.append(self.lo[p])
        if len(levels) < cfg.zone_min_touches:
            return []

        levels.sort()
        tol = cfg.zone_tol_atr * atr
        clusters = [[levels[0]]]
        for x in levels[1:]:
            if x - clusters[-1][-1] <= tol:
                clusters[-1].append(x)
            else:
                clusters.append([x])

        zones = []
        for c in clusters:
            if len(c) >= cfg.zone_min_touches:
                mid = (c[0] + c[-1]) / 2
                kind = "support" if mid < close else "resistance"
                zones.append(Zone(min(c), max(c), kind, len(c)))
        return zones

    def _signal(self, i: int, r: dict, atr: float) -> Optional[dict]:
        cfg = self.cfg
        side = reversal(r, self.recs[i - 1])
        if side == 0:
            return None

        kind = "support" if side == 1 else "resistance"
        hit = [
            z for z in self._zones(i, atr, r["close"])
            if z.kind == kind and overlaps(z.low, z.high, r["low"], r["high"])
        ]
        if not hit:
            return None
        zone = max(hit, key=lambda z: z.touches)

        ob_hit = any(o["side"] == side and overlaps(o["low"], o["high"], r["low"], r["high"])
                     for o in self.obs)
        fvg_hit = any(f["side"] == side and overlaps(f["low"], f["high"], r["low"], r["high"])
                      for f in self.fvgs)

        # Confluence: zone + reversal candle are the base (2), then OB, FVG, strong zone
        score = 2 + int(ob_hit) + int(fvg_hit) + int(zone.touches >= 3)
        if score < cfg.min_score:
            return None

        buf = cfg.stop_buffer_atr * atr
        price = r["close"]
        if side == 1:
            stop = min(r["low"], zone.low) - buf
            risk = price - stop
            target = price + cfg.rr * risk
        else:
            stop = max(r["high"], zone.high) + buf
            risk = stop - price
            target = price - cfg.rr * risk
        if risk <= 0:
            return None

        return {
            "i": i, "side": side, "price": price,
            "stop": stop, "target": target, "score": score,
            "zone": (round(zone.low, 4), round(zone.high, 4), zone.kind),
        }


# ----------------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------------
def _finish(pos: Trade, px: float, i: int, reason: str, cfg: Config) -> float:
    px *= 1 - pos.side * cfg.slippage                  # exit slippage
    gross = (px - pos.entry) * pos.qty * pos.side
    fees = (pos.entry + px) * pos.qty * cfg.fee_rate
    pos.exit_idx, pos.exit, pos.reason = i, px, reason
    pos.pnl = gross - fees
    return pos.pnl


def backtest(df: pd.DataFrame, cfg: Config):
    d = prepare(df, cfg)
    eng = SignalEngine(d, cfg)
    recs = eng.recs
    equity = cfg.initial_capital
    curve = np.full(len(recs), cfg.initial_capital)
    trades: List[Trade] = []
    pos: Optional[Trade] = None
    pending: Optional[dict] = None

    for i, r in enumerate(recs):
        # a) Fill the previous candle's signal at this candle's open
        if pos is None and pending is not None:
            side = pending["side"]
            fill = r["open"] * (1 + side * cfg.slippage)     # entry slippage
            risk_unit = (fill - pending["stop"]) * side
            reward_unit = (pending["target"] - fill) * side
            if risk_unit > 0 and reward_unit > 0:
                risk_cash = equity * cfg.risk_pct / 100
                qty = min(risk_cash / risk_unit, equity / fill)   # no leverage
                pos = Trade(side, i, fill, pending["stop"], pending["target"], qty, risk_cash)
        pending = None

        # b) Manage the open position with this candle's range.
        #    If stop and target are both inside one candle, assume the stop hit first.
        if pos is not None:
            px, reason = None, ""
            if pos.side == 1:
                if r["low"] <= pos.stop:
                    px, reason = min(pos.stop, r["open"]), "stop"
                elif r["high"] >= pos.target:
                    px, reason = max(pos.target, r["open"]), "target"
            else:
                if r["high"] >= pos.stop:
                    px, reason = max(pos.stop, r["open"]), "stop"
                elif r["low"] <= pos.target:
                    px, reason = min(pos.target, r["open"]), "target"
            if reason:
                equity += _finish(pos, px, i, reason, cfg)
                trades.append(pos)
                pos = None

        # c) Evaluate the closed candle; a signal executes on the next candle
        sig = eng.update(i)
        if pos is None and sig is not None:
            pending = sig
        curve[i] = equity

    if pos is not None:                                  # close leftovers at the end
        last = len(recs) - 1
        equity += _finish(pos, recs[last]["close"], last, "end", cfg)
        trades.append(pos)
        curve[last] = equity

    return trades, curve


def trade_stats(trades: List[Trade]) -> dict:
    if not trades:
        return {"trades": 0}
    pnl = np.array([t.pnl for t in trades])
    r_mult = np.array([t.pnl / t.risk_cash for t in trades])
    gross_win = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl <= 0].sum()
    return {
        "trades": len(trades),
        "win_rate_%": round(float(100 * (pnl > 0).mean()), 1),
        "avg_R": round(float(r_mult.mean()), 2),
        "profit_factor": round(float(gross_win / gross_loss), 2) if gross_loss > 0 else None,
        "net_pnl": round(float(pnl.sum()), 2),
    }


def equity_stats(curve: np.ndarray, cfg: Config) -> dict:
    peak = np.maximum.accumulate(curve)
    drawdown = (curve - peak) / peak
    return {
        "total_return_%": round(float(100 * (curve[-1] / cfg.initial_capital - 1)), 2),
        "max_drawdown_%": round(float(100 * drawdown.min()), 2),
    }


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df


def fetch_ohlcv(exchange_id: str, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    import ccxt  # pip install ccxt

    ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    # The newest candle may still be forming, so keep only closed candles.
    return df.iloc[:-1].reset_index(drop=True)


def latest_signal(df: pd.DataFrame, cfg: Config) -> Optional[dict]:
    d = prepare(df, cfg)
    eng = SignalEngine(d, cfg)
    result = None
    for i in range(len(d)):
        result = eng.update(i)
    return result if result and result["i"] == len(d) - 1 else None


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Crypto zone and candle signal engine with backtest")
    ap.add_argument("--csv", help="OHLC CSV file with open, high, low, close columns")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--limit", type=int, default=1000)
    args = ap.parse_args()

    if args.csv:
        df = load_csv(args.csv)
    else:
        df = fetch_ohlcv(args.exchange, args.symbol, args.timeframe, args.limit)

    cfg = Config()
    trades, curve = backtest(df, cfg)
    split = int(len(df) * 0.7)

    print("FULL PERIOD  :", trade_stats(trades), equity_stats(curve, cfg))
    print("IN-SAMPLE    :", trade_stats([t for t in trades if t.entry_idx < split]))
    print("OUT-SAMPLE   :", trade_stats([t for t in trades if t.entry_idx >= split]))

    sig = latest_signal(df, cfg)
    print("LATEST SIGNAL:", sig if sig else "none on the last closed candle")


if __name__ == "__main__":
    main()
