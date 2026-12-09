"""
server.py - serves the installable Delta Signals app and its /api/status endpoint.
Public market data only. Never places orders.

Run locally:   python server.py            then open http://localhost:8000
Environment:   PORT (8000), SYMBOL (BTCUSD), CAPITAL (1000), RISK (1),
               MIN_ACCURACY (70, floor), STRONG_ACCURACY (90), MIN_TRADES (30), DELTA_ENV (prod)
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
from signal_alert import build_alert

STATIC = Path(__file__).parent   # all web files sit next to server.py
SYMBOL = os.environ.get("SYMBOL", "BTCUSD")
CAPITAL = float(os.environ.get("CAPITAL", "1000"))
RISK = float(os.environ.get("RISK", "1"))
MIN_ACCURACY = float(os.environ.get("MIN_ACCURACY", "70"))
STRONG_ACCURACY = float(os.environ.get("STRONG_ACCURACY", "90"))
MIN_TRADES = int(os.environ.get("MIN_TRADES", "30"))
CACHE_SECONDS = 30
CFG = Config(min_score=4)
client = DeltaClient(api_key="", api_secret="", env=os.environ.get("DELTA_ENV", "prod"))
_lock = threading.Lock()
_cache = {"at": 0.0, "data": None}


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


def build_status():
    product = client.get_product(SYMBOL)
    price = float(client.get_ticker(SYMBOL)["mark_price"])
    views, sigs = {}, {}
    trig = fetch_closed(client, SYMBOL, "15m", 2000)
    for res in ("4h", "1h", "15m"):
        df = trig if res == "15m" else fetch_closed(client, SYMBOL, res, 500)
        views[res], sigs[res] = frame_view(df, price)

    out = {
        "symbol": SYMBOL,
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
                args = SimpleNamespace(symbol=SYMBOL, resolution="15m", capital=CAPITAL, risk=RISK)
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
_push_state = {"key": None}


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
    """Push each new 15m signal once. The first check only records the signal already present."""
    if not data or not data.get("signal"):
        return
    sig, key = data["signal"], data["signal"]["key"]
    if _push_state["key"] is None:
        _push_state["key"] = key
        return
    if key == _push_state["key"] or not os.path.exists(VAPID_KEY_FILE):
        return
    _push_state["key"] = key
    prefix = "STRONG " if sig["tier"] == "STRONG" else ""
    payload = {"title": f"{prefix}{sig['side']} {data['symbol']} (15m)",
               "body": sig["text"].split("\n")[0], "tag": key}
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
