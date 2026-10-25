from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import aiohttp

from aegis.config import EngineConfig
from aegis.connectors.binance import BinanceConnector
from aegis.connectors.bybit import BybitV5Connector
from aegis.journal import ConflatingMemoryRing, DollarBar, EventJournal, MarketStateSlot
from aegis.scanner import DynamicTop20Scanner, ScannedMarket


@dataclass
class DollarBarAccumulator:
    target_dollar_vol: float
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    vol_base: float = 0.0
    dollar_vol: float = 0.0
    buy_dollar: float = 0.0
    sell_dollar: float = 0.0


class SensoryCortex:
    """
    Pillar 1: Cross-Exchange Market Microstructure & Derivatives Positioning Cortex.
    Ingests live Spot + Perp L2 books, aggressor trades, Open Interest velocity,
    8h Funding Rates, Spot-Perp Basis, and real-time Forced Liquidations into the
    Zero-Copy Conflating Memory Ring.
    """

    def __init__(
        self,
        config: EngineConfig,
        ring: ConflatingMemoryRing,
        journal: EventJournal,
        on_book_tick: Optional[Callable[[MarketStateSlot], None]] = None,
    ) -> None:
        self.config = config
        self.ring = ring
        self.journal = journal
        self.on_book_tick = on_book_tick

        self.session: Optional[aiohttp.ClientSession] = None
        self.binance: Optional[BinanceConnector] = None
        self.bybit: Optional[BybitV5Connector] = None
        self.scanner = DynamicTop20Scanner(config.scanner)

        self.universe: List[str] = []
        self.venue_status: Dict[str, Any] = {}
        self._prev_bbo: Dict[str, Tuple[float, float, float, float]] = {}
        self._bar_acc: Dict[str, DollarBarAccumulator] = {}
        self._liq_events: Dict[str, Deque[Tuple[float, str, float]]] = {}
        self._seen_ws_oi: set[str] = set()
        self._stress_offsets: Dict[str, Tuple[float, float]] = {}  # symbol -> (pct_shock, start_ts)
        self._tasks: List[asyncio.Task[Any]] = []
        self.live_stream_connected: bool = False
        self.messages_per_sec: float = 0.0
        self._msg_counter: int = 0
        self._last_rate_ts: float = time.time()

    async def start(self, stop_event: asyncio.Event) -> None:
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0))
        testnet = self.config.mode.value == "TESTNET"
        self.binance = BinanceConnector(
            api_key=self.config.credentials.binance_api_key,
            api_secret=self.config.credentials.binance_api_secret,
            testnet=testnet,
            session=self.session,
        )
        self.bybit = BybitV5Connector(
            api_key=self.config.credentials.bybit_api_key,
            api_secret=self.config.credentials.bybit_api_secret,
            testnet=testnet,
            session=self.session,
        )

        b_status, y_status = await asyncio.gather(
            self.binance.probe_connectivity(),
            self.bybit.probe_connectivity(),
        )
        self.venue_status = {"binance": b_status, "bybit": y_status}
        self.journal.append("VENUE_MESH_READY", "SYSTEM", self.venue_status)

        scanned: List[ScannedMarket] = await self.scanner.scan(
            self.session, max_spread_bps=self.config.risk.max_spread_bps
        )
        self.universe = [m.symbol for m in scanned]
        now_ms = time.time() * 1000.0

        for m in scanned:
            slot = self.ring.publish_update(m.symbol)
            slot.spot_bid = m.spot_bid
            slot.spot_ask = m.spot_ask
            slot.spot_bid_qty = 12.0
            slot.spot_ask_qty = 12.0
            slot.perp_bid = m.perp_bid
            slot.perp_ask = m.perp_ask
            slot.perp_bid_qty = 15.0
            slot.perp_ask_qty = 15.0
            slot.exchange_ts_ms = now_ms
            slot.recv_ts_ns = time.time_ns()
            slot.quote_volume_24h_usd = m.quote_volume_24h_usd
            slot.price_change_24h_pct = m.price_change_24h_pct
            slot.liquidity_score = m.liquidity_score
            slot.open_interest_usd = m.open_interest_usd
            slot.oi_baseline_usd = m.open_interest_usd
            slot.funding_rate_8h = m.funding_rate_8h
            slot.funding_apr_pct = m.funding_rate_8h * 3.0 * 365.0 * 100.0
            self._recompute_microstructure(slot, is_book_event=True)

            target_dv = max(25_000.0, min(m.quote_volume_24h_usd / 2880.0, 4_000_000.0))
            self._bar_acc[m.symbol] = DollarBarAccumulator(target_dollar_vol=target_dv)
            self._liq_events[m.symbol] = deque(maxlen=200)

        # Warm-start historical bars across Top-20 in parallel so Hurst, Vol & BTC Beta work immediately
        await self._bootstrap_historical_bars()

        self.journal.append(
            "UNIVERSE_SCANNED",
            "TOP20",
            {"count": len(self.universe), "symbols": self.universe},
        )

        self._tasks = [
            asyncio.create_task(self.binance.stream_market_mesh(self.universe, self._handle_binance_ws, stop_event)),
            asyncio.create_task(self.bybit.stream_derivatives_mesh(self.universe, self._handle_deriv_ws, stop_event)),
            asyncio.create_task(self._background_maintenance_loop(stop_event)),
        ]

    async def _bootstrap_historical_bars(self) -> None:
        if not self.binance:
            return
        sem = asyncio.Semaphore(6)

        async def _load_one(sym: str) -> None:
            async with sem:
                klines: List[Any] = []
                try:
                    klines = await self.binance.fetch_klines(sym, interval="5m", limit=96)
                except Exception:
                    klines = []

                # Automatic Bybit V5 fallback if cloud shared IP hits transient Binance Vision rate limit
                if len(klines) < 30 and self.session is not None:
                    try:
                        url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={sym}&interval=5&limit=96"
                        async with self.session.get(url) as resp:
                            if resp.status == 200:
                                payload = await resp.json()
                                rows = list(reversed(payload.get("result", {}).get("list", [])))
                                klines = [
                                    [int(r[0]), r[1], r[2], r[3], r[4], r[5], 0, r[6], 0, 0, float(r[6]) * 0.5]
                                    for r in rows
                                ]
                    except Exception:
                        pass

                if not klines:
                    return
                slot = self.ring.get_or_create(sym)
                for k in klines:
                    ts_ms = int(k[0])
                    o, h, l, c, v = float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])
                    qv = float(k[7])
                    taker_buy_qv = float(k[10])
                    sell_qv = max(0.0, qv - taker_buy_qv)
                    imb = (taker_buy_qv - sell_qv) / max(qv, 1e-6)
                    slot.dollar_bars.append(
                        DollarBar(
                            symbol=sym,
                            ts_ns=ts_ms * 1_000_000,
                            open=o,
                            high=h,
                            low=l,
                            close=c,
                            volume_base=v,
                            dollar_volume=qv,
                            buy_dollar_volume=taker_buy_qv,
                            sell_dollar_volume=sell_qv,
                            imbalance_ratio=imb,
                            vwap=qv / max(v, 1e-9),
                        )
                    )
                    slot.mid_history.append((ts_ms / 1000.0, c))

        await asyncio.gather(*[_load_one(s) for s in self.universe])

    def _effective_shock_mult(self, symbol: str) -> float:
        shock_info = self._stress_offsets.get(symbol)
        if not shock_info:
            return 1.0
        pct_shock, start_ts = shock_info
        elapsed = time.time() - start_ts
        if elapsed > 24.0:
            self._stress_offsets.pop(symbol, None)
            return 1.0
        # Sharp cascade first 4 seconds, V-shape absorption recovery over next 20s
        if elapsed <= 4.0:
            factor = elapsed / 4.0
        else:
            factor = max(0.0, 1.0 - (elapsed - 4.0) / 20.0)
        return 1.0 + pct_shock * factor

    def trigger_flash_crash_stress_test(self, anchor_symbol: str = "SOLUSDT") -> Dict[str, Any]:
        """
        Injects a realistic leverage-flush stress event onto live books to verify:
        1) EMS Toxic-Flow Shield cancels resting limit orders before getting run over
        2) Regime Classifier shifts into LIQUIDATION_CASCADE
        3) Alpha Pod 1 snipes the OI wipeout + Spot CVD absorption bottom
        """
        now = time.time()
        targets = [anchor_symbol if anchor_symbol in self.ring.slots else (self.universe[0] if self.universe else "BTCUSDT")]
        if "BTCUSDT" in self.ring.slots and "BTCUSDT" not in targets:
            targets.append("BTCUSDT")
        for sym in self.universe[:6]:
            if sym not in targets:
                targets.append(sym)

        for sym in targets:
            shock = -0.022 if sym == "BTCUSDT" else -0.046
            self._stress_offsets[sym] = (shock, now)
            slot = self.ring.publish_update(sym)
            # Simulate massive forced long liquidations + OI flush + whale spot absorption
            self._liq_events.setdefault(sym, deque(maxlen=200)).append((now, "SELL", 6_500_000.0))
            slot.liq_long_usd_60s += 6_500_000.0
            slot.oi_delta_pct = -6.8
            slot.spot_cvd_rolling = abs(slot.spot_cvd_rolling) + 1_450_000.0
            slot.perp_cvd_rolling = -abs(slot.perp_cvd_rolling) - 2_100_000.0
            self._recompute_microstructure(slot, is_book_event=True)
            if self.on_book_tick:
                self.on_book_tick(slot)

        payload = {"anchor": targets[0], "affected_symbols": targets, "mode": "LEVERAGE_FLUSH_STRESS_TEST"}
        self.journal.append("STRESS_TEST_INJECTED", targets[0], payload)
        return payload

    def _recompute_microstructure(self, slot: MarketStateSlot, is_book_event: bool = False) -> None:
        mult = self._effective_shock_mult(slot.symbol)

        # Primary top-of-book selection (prefer tight live book)
        raw_bid = slot.spot_bid if slot.spot_bid > 0 else slot.perp_bid
        raw_ask = slot.spot_ask if slot.spot_ask > 0 else slot.perp_ask
        bid_qty = slot.spot_bid_qty if slot.spot_bid_qty > 0 else max(slot.perp_bid_qty, 1e-6)
        ask_qty = slot.spot_ask_qty if slot.spot_ask_qty > 0 else max(slot.perp_ask_qty, 1e-6)

        if raw_bid <= 0 or raw_ask <= 0:
            return
        if raw_ask <= raw_bid:
            raw_ask = raw_bid * 1.0001

        bid = raw_bid * mult
        ask = raw_ask * mult
        mid = 0.5 * (bid + ask)
        denom = bid_qty + ask_qty
        microprice = (bid * ask_qty + ask * bid_qty) / denom if denom > 0 else mid

        slot.mid_price = mid
        slot.microprice = microprice
        slot.spread_bps = ((ask - bid) / mid) * 10_000.0
        slot.microprice_skew_bps = ((microprice - mid) / mid) * 10_000.0

        # Spot-Perp Basis bps
        if slot.spot_bid > 0 and slot.perp_bid > 0:
            spot_mid = 0.5 * (slot.spot_bid + slot.spot_ask)
            perp_mid = 0.5 * (slot.perp_bid + slot.perp_ask)
            if spot_mid > 0:
                slot.basis_bps = ((perp_mid - spot_mid) / spot_mid) * 10_000.0

        # Cont-Kukanov-Stoikov Order Flow Imbalance (OFI)
        if is_book_event:
            prev = self._prev_bbo.get(slot.symbol)
            if prev is not None:
                pb, qb, pa, qa = prev
                term_b = (bid_qty if bid >= pb else 0.0) - (qb if bid <= pb else 0.0)
                term_a = (ask_qty if ask <= pa else 0.0) - (qa if ask >= pa else 0.0)
                ofi = term_b - term_a
                slot.ofi_raw = ofi
                alpha = 0.05
                diff = ofi - slot.ofi_ewma
                slot.ofi_ewma += alpha * diff
                slot.ofi_var = (1.0 - alpha) * (slot.ofi_var + alpha * diff * diff)
                std = math.sqrt(max(slot.ofi_var, 1e-6))
                slot.ofi_z = max(-5.0, min(5.0, (ofi - slot.ofi_ewma) / std))
            self._prev_bbo[slot.symbol] = (bid, bid_qty, ask, ask_qty)

        # Dual CVD normalized divergence: positive = Spot buyers absorbing Perp sellers
        norm_scale = max(slot.quote_volume_24h_usd / 86_400.0 * 30.0, 50_000.0)
        slot.cvd_divergence = max(
            -5.0,
            min(5.0, (slot.spot_cvd_rolling - slot.perp_cvd_rolling) / norm_scale),
        )

        now_s = time.time()
        if not slot.mid_history or (now_s - slot.mid_history[-1][0]) >= 0.4:
            slot.mid_history.append((now_s, mid))

    def _ingest_trade_for_dollar_bars(self, slot: MarketStateSlot, price: float, qty: float, is_buy: bool) -> None:
        acc = self._bar_acc.get(slot.symbol)
        if acc is None or price <= 0 or qty <= 0:
            return
        dv = price * qty
        if acc.open <= 0:
            acc.open = acc.high = acc.low = price
        else:
            acc.high = max(acc.high, price)
            acc.low = min(acc.low, price)
        acc.close = price
        acc.vol_base += qty
        acc.dollar_vol += dv
        if is_buy:
            acc.buy_dollar += dv
        else:
            acc.sell_dollar += dv

        if acc.dollar_vol >= acc.target_dollar_vol:
            imb = (acc.buy_dollar - acc.sell_dollar) / max(acc.dollar_vol, 1e-6)
            bar = DollarBar(
                symbol=slot.symbol,
                ts_ns=time.time_ns(),
                open=acc.open,
                high=acc.high,
                low=acc.low,
                close=acc.close,
                volume_base=acc.vol_base,
                dollar_volume=acc.dollar_vol,
                buy_dollar_volume=acc.buy_dollar,
                sell_dollar_volume=acc.sell_dollar,
                imbalance_ratio=imb,
                vwap=acc.dollar_vol / max(acc.vol_base, 1e-9),
            )
            slot.dollar_bars.append(bar)
            self._bar_acc[slot.symbol] = DollarBarAccumulator(target_dollar_vol=acc.target_dollar_vol)

    def _handle_binance_ws(self, msg: Dict[str, Any]) -> None:
        self.live_stream_connected = True
        self._msg_counter += 1
        stream: str = msg.get("stream", "")
        data: Dict[str, Any] = msg.get("data", {})
        if not stream or not data:
            return

        now_ns = time.time_ns()
        now_ms = now_ns / 1_000_000.0

        if stream.endswith("@bookTicker"):
            sym = data.get("s", "")
            if sym not in self.ring.slots:
                return
            slot = self.ring.publish_update(sym)
            slot.spot_bid = float(data.get("b") or slot.spot_bid)
            slot.spot_bid_qty = float(data.get("B") or slot.spot_bid_qty)
            slot.spot_ask = float(data.get("a") or slot.spot_ask)
            slot.spot_ask_qty = float(data.get("A") or slot.spot_ask_qty)
            ev_ms = float(data.get("E") or now_ms)
            slot.exchange_ts_ms = ev_ms
            slot.recv_ts_ns = now_ns
            slot.feed_latency_ms = max(0.4, min(2000.0, now_ms - ev_ms if ev_ms < now_ms + 5000 else self.binance.last_rtt_ms * 0.5))
            self._recompute_microstructure(slot, is_book_event=True)
            if self.on_book_tick:
                self.on_book_tick(slot)

        elif "@depth5" in stream:
            sym = stream.split("@")[0].upper()
            if sym not in self.ring.slots:
                return
            slot = self.ring.publish_update(sym)
            bids = [(float(p), float(q)) for p, q in data.get("bids", data.get("b", [])) if float(q) > 0]
            asks = [(float(p), float(q)) for p, q in data.get("asks", data.get("a", [])) if float(q) > 0]
            if bids and asks:
                slot.bids_l5 = bids[:5]
                slot.asks_l5 = asks[:5]
                slot.spot_bid, slot.spot_bid_qty = bids[0]
                slot.spot_ask, slot.spot_ask_qty = asks[0]
                sum_b = sum(q for _, q in slot.bids_l5)
                sum_a = sum(q for _, q in slot.asks_l5)
                slot.book_imbalance_l5 = (sum_b - sum_a) / max(sum_b + sum_a, 1e-9)
                slot.recv_ts_ns = now_ns
                self._recompute_microstructure(slot, is_book_event=True)
                if self.on_book_tick:
                    self.on_book_tick(slot)

        elif stream.endswith("@aggTrade"):
            sym = data.get("s", "")
            if sym not in self.ring.slots:
                return
            slot = self.ring.publish_update(sym)
            px = float(data.get("p") or 0.0)
            qty = float(data.get("q") or 0.0)
            # Binance `m=True` means buyer was maker -> trade aggressor was SELLER
            is_buy = not bool(data.get("m", False))
            signed_usd = (px * qty) if is_buy else -(px * qty)
            slot.spot_cvd_rolling = slot.spot_cvd_rolling * 0.992 + signed_usd
            if is_buy:
                slot.ask_trade_usd += signed_usd
            else:
                slot.bid_trade_usd += -signed_usd
            slot.trade_data_available = True
            slot.last_trade_ts = time.time()
            self._ingest_trade_for_dollar_bars(slot, px, qty, is_buy)
            self._recompute_microstructure(slot, is_book_event=False)

    def _handle_deriv_ws(self, wrapper: Dict[str, Any]) -> None:
        self.live_stream_connected = True
        self._msg_counter += 1
        source = wrapper.get("source")
        raw = wrapper.get("raw", {})
        now_s = time.time()

        if source == "OKX_PERP":
            arg = raw.get("arg", {})
            channel = arg.get("channel", "")
            rows = raw.get("data", [])
            if not rows:
                return

            if channel == "liquidation-orders":
                for block in rows:
                    inst_id = block.get("instId", "")
                    if not inst_id.endswith("-USDT-SWAP"):
                        continue
                    sym = f"{inst_id.split('-')[0]}USDT"
                    if sym not in self.ring.slots:
                        continue
                    slot = self.ring.publish_update(sym)
                    ct_val = self.bybit.okx_ct_val.get(sym, 1.0) if self.bybit else 1.0
                    for det in block.get("details", []):
                        bk_px = float(det.get("bkPx") or slot.mid_price)
                        sz = float(det.get("sz") or 0.0) * ct_val
                        usd = bk_px * sz
                        side = det.get("side", "").lower()  # sell = forced long liquidation
                        q = self._liq_events.setdefault(sym, deque(maxlen=200))
                        q.append((now_s, "SELL" if side == "sell" else "BUY", usd))
                    self._refresh_liq_window(slot, now_s)
                return

            inst_id = arg.get("instId", "")
            if not inst_id.endswith("-USDT-SWAP"):
                return
            sym = f"{inst_id.split('-')[0]}USDT"
            if sym not in self.ring.slots:
                return
            slot = self.ring.publish_update(sym)
            d = rows[0]

            if channel == "bbo-tbt":
                bids = d.get("bids", [])
                asks = d.get("asks", [])
                if bids and asks:
                    slot.perp_bid = float(bids[0][0])
                    slot.perp_bid_qty = float(bids[0][1])
                    slot.perp_ask = float(asks[0][0])
                    slot.perp_ask_qty = float(asks[0][1])
                    self._recompute_microstructure(slot, is_book_event=False)
                    if self.on_book_tick:
                        self.on_book_tick(slot)

            elif channel == "open-interest":
                oi_ccy = float(d.get("oiCcy") or 0.0)
                slot.open_interest_contracts = oi_ccy
                if slot.mid_price > 0 and oi_ccy > 0:
                    oi_usd = oi_ccy * slot.mid_price
                    if sym not in self._seen_ws_oi or slot.oi_baseline_usd <= 0:
                        self._seen_ws_oi.add(sym)
                        slot.oi_baseline_usd = oi_usd
                    else:
                        slot.oi_baseline_usd = 0.998 * slot.oi_baseline_usd + 0.002 * oi_usd
                    slot.open_interest_usd = oi_usd
                    if sym not in self._stress_offsets:
                        slot.oi_delta_pct = ((oi_usd - slot.oi_baseline_usd) / max(slot.oi_baseline_usd, 1.0)) * 100.0

            elif channel == "funding-rate":
                fr = float(d.get("fundingRate") or slot.funding_rate_8h)
                slot.funding_rate_8h = fr
                slot.funding_apr_pct = fr * 3.0 * 365.0 * 100.0

            elif channel == "trades":
                ct_val = self.bybit.okx_ct_val.get(sym, 1.0) if self.bybit else 1.0
                for tr in rows:
                    px = float(tr.get("px") or 0.0)
                    sz = float(tr.get("sz") or 0.0) * ct_val
                    is_buy = tr.get("side", "").lower() == "buy"
                    signed_usd = (px * sz) if is_buy else -(px * sz)
                    slot.perp_cvd_rolling = slot.perp_cvd_rolling * 0.992 + signed_usd
                    if is_buy:
                        slot.ask_trade_usd += signed_usd
                    else:
                        slot.bid_trade_usd += -signed_usd
                    slot.trade_data_available = True
                    slot.last_trade_ts = time.time()
                self._recompute_microstructure(slot, is_book_event=False)

        elif source == "BYBIT_V5":
            topic = raw.get("topic", "")
            data = raw.get("data")
            if not topic or not data:
                return
            parts = topic.split(".")
            sym = parts[-1]
            if sym not in self.ring.slots:
                return
            slot = self.ring.publish_update(sym)

            if topic.startswith("orderbook.") and isinstance(data, dict):
                bids = data.get("b", [])
                asks = data.get("a", [])
                if bids:
                    slot.perp_bid = float(bids[0][0])
                    slot.perp_bid_qty = float(bids[0][1])
                if asks:
                    slot.perp_ask = float(asks[0][0])
                    slot.perp_ask_qty = float(asks[0][1])
                self._recompute_microstructure(slot, is_book_event=False)

            elif topic.startswith("publicTrade.") and isinstance(data, list):
                for tr in data:
                    px = float(tr.get("p") or 0.0)
                    sz = float(tr.get("v") or 0.0)
                    is_buy = tr.get("S") == "Buy"
                    signed_usd = (px * sz) if is_buy else -(px * sz)
                    slot.perp_cvd_rolling = slot.perp_cvd_rolling * 0.992 + signed_usd
                    if is_buy:
                        slot.ask_trade_usd += signed_usd
                    else:
                        slot.bid_trade_usd += -signed_usd
                    slot.trade_data_available = True
                    slot.last_trade_ts = time.time()
                self._recompute_microstructure(slot, is_book_event=False)

            elif topic.startswith("allLiquidation."):
                rows_liq = data if isinstance(data, list) else [data]
                q = self._liq_events.setdefault(sym, deque(maxlen=200))
                for lq in rows_liq:
                    px = float(lq.get("p") or slot.mid_price)
                    sz = float(lq.get("v") or 0.0)
                    # Bybit V5: S="Buy" means long position was liquidated (forced sell) or vice versa
                    side_tag = "SELL" if lq.get("S") == "Buy" else "BUY"
                    q.append((now_s, side_tag, px * sz))
                self._refresh_liq_window(slot, now_s)

            elif topic.startswith("tickers.") and isinstance(data, dict):
                if "openInterestValue" in data:
                    oi_usd = float(data["openInterestValue"])
                    if sym not in self._seen_ws_oi or slot.oi_baseline_usd <= 0:
                        self._seen_ws_oi.add(sym)
                        slot.oi_baseline_usd = oi_usd
                    else:
                        slot.oi_baseline_usd = 0.998 * slot.oi_baseline_usd + 0.002 * oi_usd
                    slot.open_interest_usd = oi_usd
                    if sym not in self._stress_offsets:
                        slot.oi_delta_pct = ((oi_usd - slot.oi_baseline_usd) / max(slot.oi_baseline_usd, 1.0)) * 100.0
                if "fundingRate" in data:
                    slot.funding_rate_8h = float(data["fundingRate"])
                    slot.funding_apr_pct = slot.funding_rate_8h * 3.0 * 365.0 * 100.0

    def _refresh_liq_window(self, slot: MarketStateSlot, now_s: float) -> None:
        q = self._liq_events.get(slot.symbol)
        if not q:
            slot.liq_long_usd_60s = 0.0
            slot.liq_short_usd_60s = 0.0
            return
        while q and (now_s - q[0][0]) > 60.0:
            q.popleft()
        slot.liq_long_usd_60s = sum(usd for _, side, usd in q if side == "SELL")
        slot.liq_short_usd_60s = sum(usd for _, side, usd in q if side == "BUY")

    async def _background_maintenance_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            await asyncio.sleep(1.0)
            now = time.time()
            dt = max(now - self._last_rate_ts, 1e-3)
            self.messages_per_sec = round(self._msg_counter / dt, 1)
            self._msg_counter = 0
            self._last_rate_ts = now

            for slot in self.ring.slots.values():
                self._refresh_liq_window(slot, now)
                if slot.symbol in self._stress_offsets:
                    self._recompute_microstructure(slot, is_book_event=False)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        if self.session and not self.session.closed:
            await self.session.close()
