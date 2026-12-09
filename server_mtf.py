import datetime as dt
import json
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

from crypto_signal_engine import Config, SignalEngine, prepare, reversal
from delta_client import DeltaClient
from market_snapshot import trend_from_pivots
from mtf_alert import accuracy_gate, fetch_closed
from signal_alert import MIN_CANDLES, build_alert, parse_candles
from signal_alert import RESOLUTION_SECONDS as _RS
from smc_engine import analyze_smc_swing

RESOLUTION_SECONDS = {**_RS, "3m": 180}

STATIC = Path(__file__).parent
DEFAULT_SYMBOL = os.environ.get("SYMBOL", "BTCUSD")
CAPITAL = float(os.environ.get("CAPITAL", "1000"))
RISK = float(os.environ.get("RISK", "1"))
MIN_ACCURACY = float(os.environ.get("ACC_FLOOR", "80"))
STRONG_ACCURACY = float(os.environ.get("STRONG_ACCURACY", "90"))
MIN_TRADES = int(os.environ.get("MIN_TRADES", "30"))

TRIGGERS_MAIN = ("15m",)
TRIGGERS_FAST = ("5m", "3m")
ALL_TRIGGERS = TRIGGERS_MAIN + TRIGGERS_FAST

CACHE_SECONDS = 30
HISTORY = int(os.environ.get("HISTORY", "6000"))
FAST_MIN_SCORE = int(os.environ.get("FAST_MIN_SCORE", "3"))
CFG = Config(min_score=4)
CFGS = {
    res: Config(min_score=FAST_MIN_SCORE if res in ("5m", "3m") else 4)
    for res in ("15m", "5m", "3m", "30m")
}
client = DeltaClient(
    api_key="", api_secret="", env=os.environ.get("DELTA_ENV", "prod")
)
_lock = threading.Lock()
_cache = {}
_swing_cache = {}


def fetch_long(symbol, res, bars):
    import pandas as pd

    step, end, parts, left = RESOLUTION_SECONDS[res], int(time.time()), [], bars
    while left > 0:
        n = min(2000, left)
        parts.append(
            parse_candles(client.get_candles(symbol, res, end - n * step, end))
        )
        end -= n * step
        left -= n
    df = (
        pd.concat(parts[::-1])
        .drop_duplicates("time")
        .sort_values("time")
        .reset_index(drop=True)
        if "time" in parts[0].columns
        else pd.concat(parts[::-1]).reset_index(drop=True)
    )
    df = df.iloc[:-1].reset_index(drop=True)
    if len(df) < MIN_CANDLES:
        raise ValueError(
            f"{symbol} {res}: only {len(df)} closed candles, need {MIN_CANDLES}+"
        )
    return df


_memo = {}


def memo(kind, symbol, res, df, fn):
    key = (
        kind,
        symbol,
        res,
        "|".join(f"{x:.4f}" for x in df.iloc[-1][["open", "high", "low", "close"]]),
        len(df),
    )
    if key not in _memo:
        for k in [k for k in _memo if k[0] == kind and k[1] == symbol and k[2] == res]:
            del _memo[k]
        _memo[key] = fn()
    return _memo[key]


def frame_view(df, price, cfg=CFG):
    d = prepare(df, cfg)
    eng = SignalEngine(d, cfg)
    sig = None
    for i in range(len(d)):
        sig = eng.update(i)
    i = len(d) - 1
    zones = eng._zones(i, eng.recs[i]["atr"], price)

    def zone_dict(z):
        mid = (z.low + z.high) / 2
        return {
            "low": float(z.low),
            "high": float(z.high),
            "touches": int(z.touches),
            "pct": float((mid - price) / price * 100),
        }

    below = [z for z in zones if z.high < price]
    above = [z for z in zones if z.low > price]
    rv = reversal(eng.recs[i], eng.recs[i - 1])
    view = {
        "trend": trend_from_pivots(d, cfg),
        "support": zone_dict(max(below, key=lambda z: z.high)) if below else None,
        "resistance": zone_dict(min(above, key=lambda z: z.low)) if above else None,
        "last_candle": {1: "bullish reversal", -1: "bearish reversal", 0: "none"}[rv],
    }
    return view, sig


def check_trigger(symbol, res, df, sig, views, product):
    r = {"signal": None, "blocked": None, "accuracy": None}
    if sig is None:
        return r
    side = "BUY" if sig["side"] == 1 else "SELL"
    want = "UPTREND" if sig["side"] == 1 else "DOWNTREND"
    blockers = [
        f"{h.upper()} is {views[h]['trend'].split(' (')[0]}"
        for h in ("4h", "1h")
        if not views[h]["trend"].startswith(want)
    ]
    if blockers:
        r["blocked"] = f"{res} {side} blocked: " + ", ".join(blockers)
        return r
    gate = memo(
        "gate",
        symbol,
        res,
        df,
        lambda: accuracy_gate(
            df, CFGS[res], MIN_TRADES, MIN_ACCURACY, STRONG_ACCURACY
        ),
    )
    r["accuracy"] = {
        "win_rate": gate["win_rate"],
        "trades": gate["trades"],
        "passed": gate["passed"],
        "tier": gate["tier"],
    }
    if gate["passed"]:
        args = SimpleNamespace(
            symbol=symbol, resolution=res, capital=CAPITAL, risk=RISK
        )
        r["signal"] = {
            "side": side,
            "tier": gate["tier"],
            "key": "|".join(
                f"{x:.2f}" for x in df.iloc[-1][["open", "high", "low", "close"]]
            ),
            "text": build_alert(
                sig, product, args, strong=gate["tier"] == "STRONG"
            ),
        }
    else:
        r["blocked"] = (
            f"{res} {side} blocked by accuracy: {gate['win_rate']:.1f}% over "
            f"{gate['trades']} trades (need {MIN_ACCURACY:g}% and {MIN_TRADES}+)"
        )
    return r


def build_all_status(symbol):
    product = client.get_product(symbol)
    price = float(client.get_ticker(symbol)["mark_price"])
    views, sigs, frames = {}, {}, {}
    for res in ("4h", "1h") + ALL_TRIGGERS:
        df = (
            fetch_closed(client, symbol, res, 500)
            if res in ("4h", "1h")
            else fetch_long(symbol, res, HISTORY)
        )
        frames[res] = df
        views[res], sigs[res] = frame_view(df, price, CFGS.get(res, CFG))

    all_triggers = {}
    for res in ALL_TRIGGERS:
        all_triggers[res] = check_trigger(
            symbol, res, frames[res], sigs[res], views, product
        )

    return {
        "symbol": symbol,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "price": price,
        "frames": views,
        "triggers": all_triggers,
    }


def status(group="all", symbol=DEFAULT_SYMBOL):
    symbol = (symbol or DEFAULT_SYMBOL).strip().upper()
    with _lock:
        entry = _cache.get(symbol)
        if entry is None or time.time() - entry["at"] > CACHE_SECONDS:
            entry = {"data": build_all_status(symbol), "at": time.time()}
            _cache[symbol] = entry
        full = entry["data"]

    if group == "main":
        allowed = ("4h", "1h") + TRIGGERS_MAIN
        return {
            **full,
            "frames": {k: v for k, v in full["frames"].items() if k in allowed},
            "triggers": {
                k: v for k, v in full["triggers"].items() if k in TRIGGERS_MAIN
            },
        }
    elif group == "fast":
        allowed = ("4h", "1h") + TRIGGERS_FAST
        return {
            **full,
            "frames": {k: v for k, v in full["frames"].items() if k in allowed},
            "triggers": {
                k: v for k, v in full["triggers"].items() if k in TRIGGERS_FAST
            },
        }
    return full


def swing_status(symbol=DEFAULT_SYMBOL):
    symbol = (symbol or DEFAULT_SYMBOL).strip().upper()
    with _lock:
        entry = _swing_cache.get(symbol)
        if entry is None or time.time() - entry["at"] > CACHE_SECONDS:
            entry = {
                "data": analyze_smc_swing(
                    symbol=symbol, capital=CAPITAL, risk_pct=RISK
                ),
                "at": time.time(),
            }
            _swing_cache[symbol] = entry
        return entry["data"]


PUSH_FILE = Path(os.environ.get("SUBS_FILE", str(STATIC / "subscriptions.json")))
VAPID_KEY_FILE = str(STATIC / "vapid_private.pem")
VAPID_CLAIMS = {"sub": os.environ.get("VAPID_SUBJECT", "mailto:admin@example.com")}
_subs_lock = threading.Lock()
_push_state = {}


def load_subs():
    return json.loads(PUSH_FILE.read_text()) if PUSH_FILE.exists() else []


def save_subs(subs):
    PUSH_FILE.write_text(json.dumps(subs))


def add_subscription(sub):
    with _subs_lock:
        subs = load_subs()
        if not any(s.get("endpoint") == sub["endpoint"] for s in subs):
            subs.append(sub)
            save_subs(subs)


def send_push(sub, payload):
    from pywebpush import WebPushException, webpush

    try:
        webpush(
            subscription_info=sub,
            data=json.dumps(payload),
            vapid_private_key=VAPID_KEY_FILE,
            vapid_claims=dict(VAPID_CLAIMS),
        )
        return True
    except WebPushException as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in (403, 404, 410):
            return False
        print("push failed:", e, flush=True)
        return True


def maybe_push(data):
    if not data:
        return
    sym = data["symbol"]
    for res, t in data.get("triggers", {}).items():
        sig = t.get("signal")
        if not sig:
            continue
        key = sig["key"]
        state_key = f"{sym}|{res}"
        if state_key not in _push_state:
            _push_state[state_key] = key
            continue
        if key == _push_state[state_key] or not os.path.exists(VAPID_KEY_FILE):
            continue
        _push_state[state_key] = key
        prefix = "STRONG " if sig["tier"] == "STRONG" else ""
        payload = {
            "title": f"{prefix}{sig['side']} {sym} ({res})",
            "body": sig["text"].split("\n")[0],
            "tag": f"{sym}|{res}|{key}",
        }
        with _subs_lock:
            subs = load_subs()
            alive = [s for s in subs if send_push(s, payload)]
            if len(alive) != len(subs):
                save_subs(alive)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def _json(self, code, body):
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        parsed = urlparse(self.path)
        clean_path = parsed.path
        qs = parse_qs(parsed.query)
        sym = qs.get("symbol", [DEFAULT_SYMBOL])[0]

        if clean_path in ("/", "/index.html"):
            self.path = "/index.html"
            return super().do_GET()

        try:
            if clean_path == "/health":
                return self._json(200, {"ok": True, "symbol": DEFAULT_SYMBOL})

            if clean_path == "/api/status":
                group = qs.get("group", ["all"])[0]
                return self._json(200, status(group=group, symbol=sym))

            if clean_path == "/api/swing":
                return self._json(200, swing_status(symbol=sym))

            if clean_path == "/api/vapid-public-key":
                pub = os.environ.get("VAPID_PUBLIC_KEY", "")
                return self._json(200, {"publicKey": pub})

            return super().do_GET()
        except Exception as e:
            print(f"GET {clean_path} error:", e, flush=True)
            return self._json(500, {"error": str(e)})

    def do_POST(self):
        parsed = urlparse(self.path)
        clean_path = parsed.path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))

            if clean_path == "/api/subscribe":
                if "endpoint" not in body:
                    return self._json(400, {"error": "Invalid subscription"})
                add_subscription(body)
                return self._json(200, {"ok": True})

            return self._json(404, {"error": "Not found"})
        except Exception as e:
            print(f"POST {clean_path} error:", e, flush=True)
            return self._json(500, {"error": str(e)})


def poll_loop():
    while True:
        try:
            data = status(group="all", symbol=DEFAULT_SYMBOL)
            maybe_push(data)
        except Exception as e:
            print("poll error:", e, flush=True)
        time.sleep(CACHE_SECONDS)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    threading.Thread(target=poll_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Server listening on 0.0.0.0:{port}", flush=True)
    server.serve_forever()

