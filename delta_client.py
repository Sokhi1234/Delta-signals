"""
delta_client.py - minimal Delta Exchange (India) REST client.

Setup:
    pip install requests
    export DELTA_API_KEY="your_key"
    export DELTA_API_SECRET="your_secret"
    export DELTA_ENV="testnet"        # default. Switch to "prod" only after testing.

Checks:
    python delta_client.py --selftest   # offline signature and rounding tests
    python delta_client.py              # connection check (read-only)

Safety defaults:
    - testnet is the default environment
    - dry_run=True by default: orders are printed, not sent
    - max_order_size caps every order, even in live mode
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
from decimal import ROUND_DOWN, Decimal
from typing import Any, Optional
from urllib.parse import urlencode

import requests

# Keys from the India production account work only on the production URL.
# Keys from the demo account work only on the testnet URL.
ENVIRONMENTS = {
    "prod": "https://api.india.delta.exchange",
    "testnet": "https://cdn-ind.testnet.deltaex.org",
}
USER_AGENT = "python-delta-client/1.0"  # Delta requires a User-Agent header


class DeltaAPIError(Exception):
    pass


def sign_message(secret: str, method: str, timestamp: str, path: str, query: str, payload: str) -> str:
    """HMAC-SHA256 hex digest of: method + timestamp + path + query + body."""
    prehash = method + timestamp + path + query + payload
    return hmac.new(secret.encode(), prehash.encode(), hashlib.sha256).hexdigest()


def round_to_tick(price: float | str, tick_size: str) -> str:
    """Round a price down to the product's tick size. Off-tick prices are rejected."""
    tick = Decimal(tick_size)
    steps = (Decimal(str(price)) / tick).to_integral_value(rounding=ROUND_DOWN)
    return format(steps * tick, "f")


def contracts_for_qty(base_qty: float, contract_value: str) -> int:
    """Convert a base-asset amount (e.g. 0.05 BTC) into whole contracts, rounded down."""
    return int(Decimal(str(base_qty)) / Decimal(contract_value))


class DeltaClient:
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        env: str = "testnet",
        dry_run: bool = True,
        max_order_size: int = 10,
        timeout=(3, 27),
    ):
        if env not in ENVIRONMENTS:
            raise ValueError(f"env must be one of {list(ENVIRONMENTS)}")
        self.env = env
        self.base_url = ENVIRONMENTS[env]
        self.api_key = api_key
        self.api_secret = api_secret
        self.dry_run = dry_run
        self.max_order_size = max_order_size
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    # ------------------------------------------------------------------
    # Low-level request
    # ------------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        params: Optional[dict] = None,
        body: Optional[dict] = None,
        auth: bool = False,
    ) -> Any:
        query = "?" + urlencode(params) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""

        headers = {}
        if payload:
            headers["Content-Type"] = "application/json"
        if auth:
            # Signatures are valid for about 5 seconds, so timestamp each request fresh.
            ts = str(int(time.time()))
            headers["api-key"] = self.api_key
            headers["timestamp"] = ts
            headers["signature"] = sign_message(self.api_secret, method, ts, path, query, payload)

        resp = self.session.request(
            method,
            self.base_url + path + query,
            data=payload or None,
            headers=headers,
            timeout=self.timeout,
        )
        try:
            data = resp.json()
        except ValueError:
            raise DeltaAPIError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        if not data.get("success"):
            raise DeltaAPIError(json.dumps(data.get("error", data)))
        return data.get("result")

    # ------------------------------------------------------------------
    # Public market data (no key needed)
    # ------------------------------------------------------------------
    def get_product(self, symbol: str) -> dict:
        return self._request("GET", f"/v2/products/{symbol}")

    def get_ticker(self, symbol: str) -> dict:
        return self._request("GET", f"/v2/tickers/{symbol}")

    def get_candles(self, symbol: str, resolution: str, start: int, end: int) -> Any:
        """start and end are unix timestamps in seconds. Resolutions look like '1m', '5m', '1h'."""
        return self._request(
            "GET",
            "/v2/history/candles",
            params={"symbol": symbol, "resolution": resolution, "start": start, "end": end},
        )

    # ------------------------------------------------------------------
    # Account reads (key needs Read Data permission)
    # ------------------------------------------------------------------
    def get_balances(self) -> Any:
        return self._request("GET", "/v2/wallet/balances", auth=True)

    def get_positions(self) -> Any:
        return self._request("GET", "/v2/positions/margined", auth=True)

    def get_open_orders(self, product_id: Optional[int] = None) -> Any:
        params = {"states": "open,pending"}
        if product_id is not None:
            params["product_ids"] = str(product_id)
        return self._request("GET", "/v2/orders", params=params, auth=True)

    # ------------------------------------------------------------------
    # Trading (key needs Trading permission)
    # ------------------------------------------------------------------
    def place_order(
        self,
        product_id: int,
        side: str,                      # "buy" or "sell"
        size: int,                      # number of contracts, not base-asset units
        order_type: str = "limit_order",
        limit_price: Optional[str] = None,
        post_only: bool = False,
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ) -> Any:
        if not 0 < size <= self.max_order_size:
            raise ValueError(f"size {size} is outside 1..{self.max_order_size} (safety cap)")
        body = {"product_id": product_id, "side": side, "size": int(size), "order_type": order_type}
        if limit_price is not None:
            body["limit_price"] = str(limit_price)
        if post_only:
            body["post_only"] = True
        if reduce_only:
            body["reduce_only"] = True
        if client_order_id:
            body["client_order_id"] = client_order_id

        if self.dry_run:
            print("[DRY RUN] POST /v2/orders", body)
            return {"dry_run": True, **body}
        return self._request("POST", "/v2/orders", body=body, auth=True)

    def place_bracket(
        self,
        product_id: int,
        stop_price: str,
        take_profit_price: str,
        stop_order_type: str = "market_order",
    ) -> Any:
        """Attach stop loss and take profit to the open position. It closes the whole position.

        The docs example uses limit_order for the stop leg. Test whether market_order
        is accepted for the stop leg on testnet before relying on it.
        """
        body = {
            "product_id": product_id,
            "stop_loss_order": {"order_type": stop_order_type, "stop_price": str(stop_price)},
            "take_profit_order": {
                "order_type": "limit_order",
                "stop_price": str(take_profit_price),
                "limit_price": str(take_profit_price),
            },
            "bracket_stop_trigger_method": "last_traded_price",
        }
        if self.dry_run:
            print("[DRY RUN] POST /v2/orders/bracket", body)
            return {"dry_run": True, **body}
        return self._request("POST", "/v2/orders/bracket", body=body, auth=True)

    def cancel_all(self, product_id: int) -> Any:
        body = {"product_id": product_id}
        if self.dry_run:
            print("[DRY RUN] DELETE /v2/orders/all", body)
            return {"dry_run": True, **body}
        return self._request("DELETE", "/v2/orders/all", body=body, auth=True)


# ----------------------------------------------------------------------
# Offline self-test (no network). Uses the signature example from Delta's docs.
# ----------------------------------------------------------------------
def _self_test() -> None:
    # Expected value = output of the openssl command in Delta's docs:
    #   echo -n "GET1542110948/v2/orders?product_id=1&state=open" | openssl dgst -sha256 -hmac "<secret>"
    # (The example signature printed next to it in the docs does not match that command.)
    sig = sign_message(
        "7b6f39dcf660ec1c7c664f612c60410a2bd0c258416b498bf0311f94228f",
        "GET", "1542110948", "/v2/orders", "?product_id=1&state=open", "",
    )
    assert sig == "4e38dda3e6477092f360ba70399266d8145630b22bcc34c0ec7f804d5746877a", sig
    assert round_to_tick(59123.7, "0.5") == "59123.5"
    assert contracts_for_qty(0.05, "0.001") == 50
    print("self-test passed")


def main() -> None:
    key = os.environ.get("DELTA_API_KEY", "")
    secret = os.environ.get("DELTA_API_SECRET", "")
    env = os.environ.get("DELTA_ENV", "testnet")

    client = DeltaClient(key, secret, env=env, dry_run=True)
    print(f"Environment: {env} -> {client.base_url}")
    if env == "prod":
        print("WARNING: production environment. Real money.")

    product = client.get_product("BTCUSD")
    print("BTCUSD tick size:", product["tick_size"])
    print("BTCUSD contract value:", product["contract_value"], product["contract_unit_currency"])
    ticker = client.get_ticker("BTCUSD")
    print("BTCUSD mark price:", ticker.get("mark_price"))

    if key and secret:
        print("Balances:", client.get_balances())
        print("Open positions:", client.get_positions())
    else:
        print("DELTA_API_KEY / DELTA_API_SECRET not set: public checks only.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _self_test()
    else:
        main()
