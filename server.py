import base64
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
from signal_alert import build_alert

STATIC = Path(__file__).parent
DEFAULT_SYMBOLS = ["BTCUSD", "ETHUSD", "SOLUSD", "XAUTUSD", "PAXGUSD", "XRPUSD", "BNBUSD", "DOGEUSD"]
SYMBOLS = [s.strip().upper() for s in os.environ.get("SYMBOLS", ",".join(DEFAULT_SYMBOLS)).split(",") if s.strip()]
CAPITAL = float(os.environ.get("CAPITAL", "1000"))
RISK = float(os.environ.get("RISK", "1"))
MIN_ACCURACY = float(os.environ.get("MIN_ACCURACY", "70"))
STRONG_ACCURACY = float(os.environ.get("STRONG_ACCURACY", "90"))
MIN_TRADES = int(os.environ.get("MIN_TRADES", "30"))
CACHE_SECONDS = 15
CFG = Config(min_score=4)
client = DeltaClient(api_key="", api_secret="", env=os.environ.get("DELTA_ENV", "prod"))
_lock = threading.Lock()
_cache = {}


def frame_view(df, price):
    d = prepare(df, CFG)
    eng = SignalEngine(d, CFG)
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
        "trend": trend_from_pivots(d, CFG),
        "support": zone_dict(max(below, key=lambda z: z.high)) if below else None,
        "resistance": zone_dict(min(above, key=lambda z: z.low)) if above else None,
        "last_candle": {1: "bullish reversal", -1: "bearish reversal", 0: "none"}[rv],
    }
    return view, sig


def build_status(symbol: str):
    product = client.get_product(symbol)
    price = float(client.get_ticker(symbol)["mark_price"])
    views, sigs = {}, {}
    trig = fetch_closed(client, symbol, "15m", 2000)
    for res in ("4h", "1h", "15m"):
        df = trig if res == "15m" else fetch_closed(client, symbol, res, 500)
        views[res], sigs[res] = frame_view(df, price)

    out = {
        "symbol": symbol,
        "symbols": SYMBOLS,
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "price": price, "frames": views, "signal": None, "blocked": None, "accuracy": None,
    }
    sig = sigs["15m"]
    if sig is not None:
        side = "BUY" if sig["side"] == 1 else "SELL"
        want = "UPTREND" if sig["side"] == 1 else "DOWNTREND"
        blockers = [f"{r.upper()} is {views[r]['trend'].split(' (')[0]}"
                    for r in ("4h", "1h") if not views[r]["trend"].startswith(want)]
        if blockers:
            out["blocked"] = f"15m {side} blocked: " + ", ".join(blockers)
        else:
            gate = accuracy_gate(trig, CFG, MIN_TRADES, MIN_ACCURACY, STRONG_ACCURACY)
            out["accuracy"] = {"win_rate": gate["win_rate"], "trades": gate["trades"],
                               "passed": gate["passed"], "tier": gate["tier"]}
            if gate["passed"]:
                args = SimpleNamespace(symbol=symbol, resolution="15m", capital=CAPITAL, risk=RISK)
                out["signal"] = {
                    "side": side,
                    "tier": gate["tier"],
                    "key": "|".join(f"{x:.2f}" for x in trig.iloc[-1][["open", "high", "low", "close"]]),
                    "text": build_alert(sig, product, args, strong=gate["tier"] == "STRONG"),
                }
            else:
                out["blocked"] = (f"15m {side} blocked by accuracy: {gate['win_rate']:.1f}% over "
                                  f"{gate['trades']} trades (need {MIN_ACCURACY:g}% and {MIN_TRADES}+)")
    return out


def get_chart_candles(symbol: str, resolution="15m", bars=120):
    res_sec = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}.get(resolution, 900)
    end = int(time.time())
    start = end - bars * res_sec
    raw = client.get_candles(symbol, resolution, start, end)
    candles = []
    if isinstance(raw, list):
        for c in raw:
            candles.append({
                "time": int(c["time"]),
                "open": float(c["open"]),
                "high": float(c["high"]),
                "low": float(c["low"]),
                "close": float(c["close"]),
            })
        candles.sort(key=lambda x: x["time"])
    return candles


def status(symbol: str):
    symbol = symbol.upper()
    with _lock:
        entry = _cache.get(symbol)
        if entry is None or time.time() - entry["at"] > CACHE_SECONDS:
            data = build_status(symbol)
            _cache[symbol] = {"data": data, "at": time.time()}
        return _cache[symbol]["data"]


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
    from pywebpush import WebPushException, webpush
    try:
        webpush(subscription_info=sub, data=json.dumps(payload),
                vapid_private_key=VAPID_KEY_FILE, vapid_claims=dict(VAPID_CLAIMS))
        return True
    except WebPushException as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in (403, 404, 410):
            return False
        return True


def maybe_push(data):
    if not data or not data.get("signal"):
        return
    sym = data["symbol"]
    sig, key = data["signal"], data["signal"]["key"]
    if sym not in _push_state:
        _push_state[sym] = key
        return
    if key == _push_state[sym] or not os.path.exists(VAPID_KEY_FILE):
        return
    _push_state[sym] = key
    prefix = "STRONG " if sig["tier"] == "STRONG" else ""
    label = f"{sym} (GOLD)" if sym in ("XAUTUSD", "PAXGUSD") else sym
    payload = {"title": f"{prefix}{sig['side']} {label} (15m)",
               "body": sig["text"].split("\n")[0], "tag": f"{sym}-{key}"}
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
        qs = parse_qs(parsed.query)
        sym = qs.get("symbol", [SYMBOLS[0]])[0].upper()

        if parsed.path == "/api/vapid-public-key":
            return self._json(200, {"key": vapid_public_key()})
        if parsed.path == "/api/symbols":
            return self._json(200, {"symbols": SYMBOLS})
        if parsed.path == "/api/candles":
            res = qs.get("res", ["15m"])[0]
            try:
                return self._json(200, {"candles": get_chart_candles(sym, res, 120)})
            except Exception as e:
                return self._json(503, {"error": str(e)})
        if parsed.path != "/api/status":
            return super().do_GET()
        try:
            self._json(200, status(sym))
        except Exception as e:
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
    while True:
        for sym in SYMBOLS:
            try:
                maybe_push(status(sym))
            except Exception as e:
                print(f"refresh failed ({sym}):", e, flush=True)
            time.sleep(2)
        time.sleep(CACHE_SECONDS)


def ensure_vapid():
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
    if os.environ.get("VAPID_PUBLIC_KEY"):
        return os.environ["VAPID_PUBLIC_KEY"]
    from cryptography.hazmat.primitives import serialization
    key = serialization.load_pem_private_key(Path(VAPID_KEY_FILE).read_bytes(), password=None)
    raw = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    ensure_vapid()
    threading.Thread(target=refresh_forever, daemon=True).start()
    print(f"Delta Signals running on port {port} | Symbols: {SYMBOLS}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
