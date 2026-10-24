from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlencode
import aiohttp


class BinanceConnector:
    """
    Production Binance USD-M Perpetuals + Spot Connector.
    - Full HMAC-SHA256 authenticated execution with clientOrderId idempotency (fixes blind retry bug)
    - Supports AWS Tokyo native fstream.binance.com / fapi.binance.com
    - Transparently auto-falls back to Binance Vision (data-api.binance.vision / wss://data-stream.binance.vision)
      when CloudFront returns HTTP 451 geo-restriction on US IPs.
    """

    MAINNET_FAPI = "https://fapi.binance.com"
    TESTNET_FAPI = "https://testnet.binancefuture.com"
    VISION_API = "https://data-api.binance.vision"

    MAINNET_FWS = "wss://fstream.binance.com/stream"
    TESTNET_FWS = "wss://stream.binancefuture.com/stream"
    VISION_WS = "wss://data-stream.binance.vision/stream"

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> None:
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self._external_session = session is not None
        self.session = session
        self.geo_fallback_active: bool = False
        self.active_ws_endpoint: str = self.TESTNET_FWS if testnet else self.MAINNET_FWS
        self.active_rest_endpoint: str = self.TESTNET_FAPI if testnet else self.MAINNET_FAPI
        self.last_rtt_ms: float = 0.0

    async def ensure_session(self) -> aiohttp.ClientSession:
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=8.0)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    async def probe_connectivity(self) -> Dict[str, Any]:
        """Measures venue RTT and automatically selects geo-unblocked endpoint if on US IP."""
        s = await self.ensure_session()
        target = self.TESTNET_FAPI if self.testnet else self.MAINNET_FAPI
        t0 = time.perf_counter()
        try:
            async with s.get(f"{target}/fapi/v1/time") as resp:
                if resp.status == 200:
                    self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                    self.geo_fallback_active = False
                    self.active_rest_endpoint = target
                    self.active_ws_endpoint = self.TESTNET_FWS if self.testnet else self.MAINNET_FWS
                    return {
                        "venue": "BINANCE_USDM",
                        "endpoint": self.active_rest_endpoint,
                        "ws_endpoint": self.active_ws_endpoint,
                        "rtt_ms": round(self.last_rtt_ms, 2),
                        "geo_mode": "DIRECT_PERP",
                    }
        except Exception:
            pass

        # Automatic seamless fallback to live Binance Vision real-time stream + Testnet execution endpoint
        # v3.0.3: this path MUST NEVER raise. A single unreachable venue used to throw,
        # asyncio.gather() propagated it, and the whole sensory boot died silently —
        # leaving the cockpit running with 0 coins and no data.
        t1 = time.perf_counter()
        try:
            async with s.get(f"{self.VISION_API}/api/v3/time") as resp:
                resp.raise_for_status()
                self.last_rtt_ms = (time.perf_counter() - t1) * 1000.0
                self.geo_fallback_active = True
                self.active_rest_endpoint = self.VISION_API
                self.active_ws_endpoint = self.VISION_WS
                return {
                    "venue": "BINANCE_VISION_LIVE",
                    "endpoint": self.VISION_API,
                    "ws_endpoint": self.VISION_WS,
                    "rtt_ms": round(self.last_rtt_ms, 2),
                    "geo_mode": "US_GEO_BRIDGE_ACTIVE (Deploy AWS Tokyo ap-northeast-1 for 1.5ms Direct fapi)",
                }
        except Exception as exc:
            self.last_connect_error = f"{type(exc).__name__}: {exc}"

        # Last resort: report DEGRADED instead of crashing the engine.
        self.geo_fallback_active = False
        return {
            "venue": "BINANCE_UNREACHABLE",
            "endpoint": self.active_rest_endpoint,
            "ws_endpoint": self.active_ws_endpoint,
            "rtt_ms": None,
            "geo_mode": "DEGRADED",
            "error": getattr(self, "last_connect_error", "unknown"),
        }

    def _sign_params(self, params: Dict[str, Any]) -> str:
        params["timestamp"] = int(time.time() * 1000)
        params.setdefault("recvWindow", 5000)
        query = urlencode(params)
        sig = hmac.new(
            self.api_secret.encode("utf-8"),
            query.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{query}&signature={sig}"

    @property
    def _exec_base(self) -> str:
        return self.TESTNET_FAPI if (self.testnet or self.geo_fallback_active) else self.MAINNET_FAPI

    async def query_order_idempotent(self, symbol: str, client_order_id: str) -> Optional[Dict[str, Any]]:
        """Always query order state by deterministic clientOrderId BEFORE any retry attempt."""
        s = await self.ensure_session()
        signed_qs = self._sign_params({"symbol": symbol, "origClientOrderId": client_order_id})
        headers = {"X-MBX-APIKEY": self.api_key}
        async with s.get(f"{self._exec_base}/fapi/v1/order?{signed_qs}", headers=headers) as resp:
            if resp.status == 200:
                return await resp.json()
            return None

    async def place_order_idempotent(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        client_order_id: str,
        price: Optional[float] = None,
        post_only: bool = True,
        reduce_only: bool = False,
        stop_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Places an idempotent order on Binance USD-M Futures.
        On timeout/5xx ambiguity, inspects existing order via clientOrderId instead of duplicating risk.
        """
        s = await self.ensure_session()
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side.upper(),
            "type": order_type.upper(),
            "quantity": f"{quantity:.6f}".rstrip("0").rstrip("."),
            "newClientOrderId": client_order_id[:36],
        }
        if price is not None and order_type.upper() == "LIMIT":
            params["price"] = f"{price:.6f}".rstrip("0").rstrip(".")
            params["timeInForce"] = "GTX" if post_only else "GTC"  # GTX = Post-Only Maker on Binance FAPI
        if stop_price is not None:
            params["stopPrice"] = f"{stop_price:.6f}".rstrip("0").rstrip(".")
            params["workingType"] = "MARK_PRICE"
        if reduce_only:
            params["reduceOnly"] = "true"

        headers = {"X-MBX-APIKEY": self.api_key}
        try:
            signed_qs = self._sign_params(params)
            async with s.post(f"{self._exec_base}/fapi/v1/order?{signed_qs}", headers=headers) as resp:
                data = await resp.json()
                if resp.status >= 500:
                    existing = await self.query_order_idempotent(symbol, client_order_id)
                    if existing:
                        return existing
                return data
        except asyncio.TimeoutError:
            existing = await self.query_order_idempotent(symbol, client_order_id)
            if existing is not None:
                return existing
            raise

    async def cancel_order(self, symbol: str, client_order_id: str) -> Dict[str, Any]:
        s = await self.ensure_session()
        signed_qs = self._sign_params({"symbol": symbol, "origClientOrderId": client_order_id[:36]})
        headers = {"X-MBX-APIKEY": self.api_key}
        async with s.delete(f"{self._exec_base}/fapi/v1/order?{signed_qs}", headers=headers) as resp:
            return await resp.json()

    async def cancel_all_open_orders(self, symbol: str) -> Dict[str, Any]:
        s = await self.ensure_session()
        signed_qs = self._sign_params({"symbol": symbol})
        headers = {"X-MBX-APIKEY": self.api_key}
        async with s.delete(f"{self._exec_base}/fapi/v1/allOpenOrders?{signed_qs}", headers=headers) as resp:
            return await resp.json()

    async def fetch_klines(self, symbol: str, interval: str = "5m", limit: int = 120) -> List[List[Any]]:
        """Fetches real historical candles for instant warm-start indicator & walk-forward calibration."""
        s = await self.ensure_session()
        if not self.geo_fallback_active and not self.testnet:
            url = f"{self.MAINNET_FAPI}/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}"
        else:
            url = f"{self.VISION_API}/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
        async with s.get(url) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def stream_market_mesh(
        self,
        symbols: List[str],
        on_message: Callable[[Dict[str, Any]], None],
        stop_event: asyncio.Event,
    ) -> None:
        """
        Streams live L2 depth5@100ms + bookTicker + aggTrade across Top-20 universe with auto-reconnect.
        """
        s = await self.ensure_session()
        streams: List[str] = []
        for sym in symbols:
            low = sym.lower()
            streams.append(f"{low}@bookTicker")
            streams.append(f"{low}@depth5@100ms")
            streams.append(f"{low}@aggTrade")

        ws_url = f"{self.active_ws_endpoint}?streams={'/'.join(streams)}"
        backoff = 1.0
        while not stop_event.is_set():
            try:
                async with s.ws_connect(ws_url, heartbeat=15.0) as ws:
                    backoff = 1.0
                    async for msg in ws:
                        if stop_event.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            on_message(msg.json())
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(min(backoff, 10.0))
                backoff *= 1.6

    async def close(self) -> None:
        if not self._external_session and self.session and not self.session.closed:
            await self.session.close()
