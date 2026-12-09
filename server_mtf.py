"""
server_mtf.py - NEW file, the old files stay unchanged. Serves the installable Delta Signals app and its /api/status endpoint.
Public market data only. Never places orders.

Run locally:   python server.py            then open http://localhost:8000
Environment:   PORT (8000), SYMBOL (BTCUSD), CAPITAL (1000), RISK (1),
               ACC_FLOOR (80, floor), STRONG_ACCURACY (90), MIN_TRADES (30), DELTA_ENV (prod), HISTORY (6000), FAST_MIN_SCORE (3),
               TRIGGERS (15m,5m,3m)
Install on a phone needs HTTPS, so deploy this on an HTTPS host (see README in the reply).
"""
import base64
import datetime as dt
import json
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from crypto_signal_engine import Config, SignalEngine, prepare, reversal
from delta_client import DeltaClient
from market_snapshot import trend_from_pivots
from mtf_alert import accuracy_gate, fetch_closed
from signal_alert import MIN_CANDLES, parse_candles
from signal_alert import RESOLUTION_SECONDS as _RS

RESOLUTION_SECONDS = {**_RS, "3m": 180}   # the old signal_alert.py has no 3m, so it is added here
from signal_alert import build_alert

STATIC = Path(__file__).parent   # all web files sit next to server.py
SYMBOL = os.environ.get("SYMBOL", "BTCUSD")
CAPITAL = float(os.environ.get("CAPITAL", "1000"))
RISK = float(os.environ.get("RISK", "1"))
MIN_ACCURACY = float(os.environ.get("ACC_FLOOR", "80"))   # own name, so the old MIN_ACCURACY=70 on Render does not apply
STRONG_ACCURACY = float(os.environ.get("STRONG_ACCURACY", "90"))
MIN_TRADES = int(os.environ.get("MIN_TRADES", "30"))
TRIGGERS = tuple(t.strip() for t in os.environ.get("TRIGGERS", "15m,5m,3m").split(",") if t.strip())
CACHE_SECONDS = 30
HISTORY = int(os.environ.get("HISTORY", "6000"))            # candles per trigger timeframe for the accuracy test
FAST_MIN_SCORE = int(os.environ.get("FAST_MIN_SCORE", "3"))  # score needed on 5m/3m (15m stays at 4)
CFG = Config(min_score=4)
CFGS = {res: Config(min_score=FAST_MIN_SCORE if res in ("5m", "3m") else 4) for res in ("15m", "5m", "3m", "30m")}
client = DeltaClient(api_key="", api_secret="", env=os.environ.get("DELTA_ENV", "prod"))
_lock = threading.Lock()
_cache = {"at": 0.0, "data": None}


def fetch_long(res, bars):
    """Closed candles, fetched in pieces of 2000 (the API limit) so the accuracy test sees more trades."""
    import pandas as pd
    step, end, parts, left = RESOLUTION_SECONDS[res], int(time.time()), [], bars
    while left > 0:
        n = min(2000, left)
        parts.append(parse_candles(client.get_candles(SYMBOL, res, end - n * step, end)))
        end -= n * step
        left -= n
    df = pd.concat(parts[::-1]).drop_duplicates("time").sort_values("time").reset_index(drop=True) \
        if "time" in parts[0].columns else pd.concat(parts[::-1]).reset_index(drop=True)
    df = df.iloc[:-1].reset_index(drop=True)                  # closed candles only
    if len(df) < MIN_CANDLES:
        raise ValueError(f"{res}: only {len(df)} closed candles, need {MIN_CANDLES}+")
    return df


_memo = {}   # (kind, resolution, last candle) -> result, so unchanged candles are not recomputed


def memo(kind, res, df, fn):
    key = (kind, res, "|".join(f"{x:.4f}" for x in df.iloc[-1][["open", "high", "low", "close"]]), len(df))
    if key not in _memo:
        for k in [k for k in _memo if k[0] == kind and k[1] == res]:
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
        return {"low": float(z.low), "high": float(z.high), "touches": int(z.touches),
                "pct": float((mid - price) / price * 100)}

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


def check_trigger(res, df, sig, views, product):
    """Gate one trigger timeframe: 4H and 1H must agree, then the accuracy test must pass."""
    r = {"signal": None, "blocked": None, "accuracy": None}
    if sig is None:
        return r
    side = "BUY" if sig["side"] == 1 else "SELL"
    want = "UPTREND" if sig["side"] == 1 else "DOWNTREND"
    blockers = [f"{h.upper()} is {views[h]['trend'].split(' (')[0]}"
                for h in ("4h", "1h") if not views[h]["trend"].startswith(want)]
    if blockers:
        r["blocked"] = f"{res} {side} blocked: " + ", ".join(blockers)
        return r
    gate = memo("gate", res, df, lambda: accuracy_gate(df, CFGS[res], MIN_TRADES, MIN_ACCURACY, STRONG_ACCURACY))
    r["accuracy"] = {"win_rate": gate["win_rate"], "trades": gate["trades"],
                     "passed": gate["passed"], "tier": gate["tier"]}
    if gate["passed"]:
        args = SimpleNamespace(symbol=SYMBOL, resolution=res, capital=CAPITAL, risk=RISK)
        r["signal"] = {
            "side": side,
            "tier": gate["tier"],
            "key": "|".join(f"{x:.2f}" for x in df.iloc[-1][["open", "high", "low", "close"]]),
            "text": build_alert(sig, product, args, strong=gate["tier"] == "STRONG"),
        }
    else:
        r["blocked"] = (f"{res} {side} blocked by accuracy: {gate['win_rate']:.1f}% over "
                        f"{gate['trades']} trades (need {MIN_ACCURACY:g}% and {MIN_TRADES}+)")
    return r


def build_status():
    product = client.get_product(SYMBOL)
    price = float(client.get_ticker(SYMBOL)["mark_price"])
    views, sigs, frames = {}, {}, {}
    for res in ("4h", "1h") + TRIGGERS:
        df = fetch_closed(client, SYMBOL, res, 500) if res in ("4h", "1h") else fetch_long(res, HISTORY)
        frames[res] = df
        views[res], sigs[res] = frame_view(df, price, CFGS.get(res, CFG))

    out = {
        "symbol": SYMBOL,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "price": price, "frames": views, "triggers": {},
    }
    for res in TRIGGERS:
        out["triggers"][res] = check_trigger(res, frames[res], sigs[res], views, product)
    return out


def status():
    with _lock:
        if _cache["data"] is None or time.time() - _cache["at"] > CACHE_SECONDS:
            _cache["data"] = build_status()
            _cache["at"] = time.time()
        return _cache["data"]


PUSH_FILE = Path(os.environ.get("SUBS_FILE", "subscriptions.json"))
VAPID_KEY_FILE = "vapid_private.pem"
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
    """Send one push. Returns False when the browser has dropped the subscription."""
    from pywebpush import WebPushException, webpush   # imported here, so the rest works without it
    try:
        webpush(subscription_info=sub, data=json.dumps(payload),
                vapid_private_key=VAPID_KEY_FILE, vapid_claims=dict(VAPID_CLAIMS))
        return True
    except WebPushException as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in (403, 404, 410):
            return False
        print("push failed:", e, flush=True)
        return True


def maybe_push(data):
    """Push each new signal once per timeframe. The first check only records what is already present."""
    if not data:
        return
    for res, t in data.get("triggers", {}).items():
        sig = t.get("signal")
        if not sig:
            continue
        key = sig["key"]
        if res not in _push_state:
            _push_state[res] = key
            continue
        if key == _push_state[res] or not os.path.exists(VAPID_KEY_FILE):
            continue
        _push_state[res] = key
        prefix = "STRONG " if sig["tier"] == "STRONG" else ""
        payload = {"title": f"{prefix}{sig['side']} {data['symbol']} ({res})",
                   "body": sig["text"].split("\n")[0], "tag": f"{res}|{key}"}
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
        if self.path.split("?")[0] in ("/", "/index.html"):
            self.path = "/index_mtf.html"                 # new page, old index.html untouched
        if self.path.startswith("/api/vapid-public-key"):
            return self._json(200, {"key": vapid_public_key()})
        if not self.path.startswith("/api/status"):
            return super().do_GET()
        try:
            self._json(200, status())
        except Exception as e:                        # network or data problem: tell the app
            self._json(503, {"error": str(e)})

    def do_POST(self):
        if not self.path.startswith("/api/subscribe"):
            return self._json(404, {"error": "not found"})
        try:
            sub = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if "endpoint" not in sub:
                raise ValueError("missing endpoint")
            add_subscription(sub)
            self._json(201, {"ok": True})
        except (ValueError, KeyError) as e:
            self._json(400, {"error": str(e)})


def refresh_forever():
    """Keep the cache warm, and push each new signal once."""
    while True:
        try:
            maybe_push(status())
        except Exception as e:
            print("refresh failed:", e, flush=True)
        time.sleep(CACHE_SECONDS)


def ensure_vapid():
    """Use VAPID_PRIVATE_KEY if it is set. Otherwise create a key once and keep it in a file."""
    pem = os.environ.get("VAPID_PRIVATE_KEY")
    if pem:
        Path(VAPID_KEY_FILE).write_text(pem.replace("\\n", "\n"))
    elif not Path(VAPID_KEY_FILE).exists():
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        key = ec.generate_private_key(ec.SECP256R1())
        Path(VAPID_KEY_FILE).write_bytes(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption()))


def vapid_public_key() -> str:
    """The key the browser needs: base64url of the uncompressed public point."""
    if os.environ.get("VAPID_PUBLIC_KEY"):
        return os.environ["VAPID_PUBLIC_KEY"]
    from cryptography.hazmat.primitives import serialization
    key = serialization.load_pem_private_key(Path(VAPID_KEY_FILE).read_bytes(), password=None)
    raw = key.public_key().public_bytes(serialization.Encoding.X962,
                                        serialization.PublicFormat.UncompressedPoint)
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    ensure_vapid()
    threading.Thread(target=refresh_forever, daemon=True).start()
    print(f"Delta Signals running on port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
