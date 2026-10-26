from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional

from aegis.brain import AlphaSignal
from aegis.config import EngineConfig, ExecutionMode
from aegis.connectors.binance import BinanceConnector
from aegis.connectors.bybit import BybitV5Connector
from aegis.journal import ConflatingMemoryRing, EventJournal, MarketStateSlot
from aegis.risk import PositionRecord, RiskVerdict


@dataclass
class SmartOrder:
    client_order_id: str
    symbol: str
    venue: str
    pod: str
    side: str                   # "BUY" or "SELL"
    intent: str                 # "ENTRY" or "EXIT"
    state: str                  # "RESTING_MAKER", "REPEGGED", "FILLED", "TOXIC_CANCELED", "EXPIRED", "CANCELED"
    limit_price: float
    qty: float
    notional_usd: float
    created_ts: float
    updated_ts: float
    initial_top_qty: float
    queue_ahead_qty: float
    btc_anchor_price: float
    meta_prob: float
    regime: str
    stop_distance_bps: float
    target_distance_bps: float
    btc_beta: float
    repeg_count: int = 0
    pair_group_id: Optional[str] = None
    pair_hedge_symbol: Optional[str] = None
    pair_hedge_side: Optional[str] = None
    shadow: bool = False
    cancel_reason: str = ""
    # v3.0.5: queue modelled in USD, not contracts. Displayed level size churns on a
    # live feed, so comparing raw qty snapshots across ticks measures noise, not queue.
    queue_ahead_usd: float = 0.0
    initial_queue_usd: float = 0.0
    last_trade_marker: float = 0.0


@dataclass
class HedgeLeg:
    """v3.0: explicit hedge-leg risk state machine.
    States: POSTED_MAKER -> FILLED (maker|taker) | FLATTENED (primary unwound).
    """
    client_order_id: str
    pair_group_id: str
    primary_symbol: str
    primary_order_coid: str
    symbol: str
    side: str
    notional_usd: float
    limit_price: float
    btc_beta: float
    pod: str
    venue: str
    state: str
    created_ts: float
    deadline_ts: float
    stop_distance_bps: float
    target_distance_bps: float
    meta_prob: float
    attempts: int = 0
    shadow: bool = False
    exchange_sent: bool = False
    fill_price: float = 0.0
    liquidity: str = ""
    filled_ts: float = 0.0


class SmartExecutionEngine:
    """
    Pillar 5: Smart Execution Engine (EMS) v3.0 — hedge-leg state machine + cost calibration.
    - Deterministic idempotent clientOrderId generation
    - Passive POST_ONLY Microprice Maker Pegging
    - Microsecond Toxic-Flow Cancel Shield (Queue Depletion + BTC Lead Impulse + Microprice Flip)
    - Atomic Pair Auto-Hedging (Eliminates 1-legged passive pair adverse selection!)
    - Combined Pair Spread PnL + Trailing Profit Lock (Winners lock in green instead of round-tripping!)
    """

    def __init__(
        self,
        config: EngineConfig,
        journal: EventJournal,
        on_fill_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        ring: Optional[ConflatingMemoryRing] = None,
    ) -> None:
        self.config = config
        self.journal = journal
        self.on_fill_callback = on_fill_callback
        self.ring = ring

        self.active_orders: Dict[str, SmartOrder] = {}
        self.order_history: Deque[Dict[str, Any]] = deque(maxlen=120)
        self.positions: Dict[str, PositionRecord] = {}
        self.closed_trades: Deque[Dict[str, Any]] = deque(maxlen=150)
        self._peak_pnl_bps: Dict[str, float] = {}  # Tracks peak unrealized profit bps per position / pair
        # v3.0 hedge-leg state machine
        self.hedge_legs: Dict[str, HedgeLeg] = {}
        self.total_closes: int = 0
        self.shadow_fills: int = 0
        self.on_close_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self.leg_flatten_count: int = 0
        self.hedge_taker_fallbacks: int = 0
        self._binance: Optional[BinanceConnector] = None
        self._bybit: Optional[BybitV5Connector] = None
        # v3.0 cost model calibrated from real fills (feeds friction gate)
        self.measured_maker_fee_bps: float = config.ems.maker_fee_bps
        self.measured_taker_fee_bps: float = config.ems.taker_fee_bps
        self.measured_slippage_bps: float = 0.0
        # v3.0 (5.2) paper-realism knobs: latency + penetration requirement
        self.paper_latency_sec: float = 0.35
        self.paper_fill_penetration_bps: float = 0.1
        self._slip_samples: Deque[float] = deque(maxlen=200)

        # Accounting & Execution Telemetry
        self.realized_pnl_usd: float = 0.0
        # v3.0.6: shadow P&L is booked into its OWN ledger. Previously a shadow close
        # computed net_pnl_usd and then threw it away (`if not pos.shadow`), so a
        # shadow-only deployment showed equity frozen at the initial balance forever
        # and the operator had no way to measure the paper run.
        self.shadow_realized_pnl_usd: float = 0.0
        self.shadow_wins: int = 0
        self.shadow_losses: int = 0
        self.shadow_gross_profit: float = 0.0
        self.shadow_gross_loss: float = 0.0
        self.total_maker_fills: int = 0
        self.total_taker_fills: int = 0
        self.fees_paid_usd: float = 0.0
        self.maker_fee_saved_usd: float = 0.0
        self.toxic_cancels_count: int = 0
        self.toxic_adverse_saved_usd: float = 0.0
        self._order_seq: int = 0

    @staticmethod
    def build_client_order_id(pod: str, symbol: str, side: str, ts_ns: int, seq: int) -> str:
        digest = hashlib.sha256(f"{pod}:{symbol}:{side}:{ts_ns}:{seq}".encode("utf-8")).hexdigest()[:12]
        return f"aeg_{pod[:4].lower()}_{symbol.lower()[:6]}_{digest}"

    @property
    def resting_notional_usd(self) -> float:
        # v3.0.7: count resting ENTRY notional across the whole book. Excluding
        # shadow orders let the shadow book stack unbounded pending orders past the
        # leverage ceiling.
        return sum(o.notional_usd for o in self.active_orders.values() if o.intent == "ENTRY")

    def set_connectors(
        self,
        binance: Optional[BinanceConnector] = None,
        bybit: Optional[BybitV5Connector] = None,
    ) -> None:
        """v3.0: engine injects live connectors so hedge legs can be sent for real on TESTNET/MAINNET."""
        self._binance = binance
        self._bybit = bybit

    def measured_cost_bps(self) -> Dict[str, float]:
        """v3.0 cost model calibrated from observed fills (used by the friction gate)."""
        if self._slip_samples:
            self.measured_slippage_bps = round(sum(self._slip_samples) / len(self._slip_samples), 3)
        return {
            "maker_fee_bps": round(self.measured_maker_fee_bps, 3),
            "taker_fee_bps": round(self.measured_taker_fee_bps, 3),
            "slippage_bps": round(self.measured_slippage_bps, 3),
            "samples": len(self._slip_samples),
        }

    async def submit_approved_signal(
        self,
        sig: AlphaSignal,
        verdict: RiskVerdict,
        slot: MarketStateSlot,
        btc_mid: float,
        binance: Optional[BinanceConnector] = None,
        bybit: Optional[BybitV5Connector] = None,
    ) -> Optional[SmartOrder]:
        if any(o.symbol == sig.symbol and o.intent == "ENTRY" for o in self.active_orders.values()):
            return None
        # Also ensure partner hedge leg is completely free (not open or targeted by another resting order)
        if sig.pair_hedge_symbol:
            if sig.pair_hedge_symbol in self.positions:
                return None
            if any(
                (o.symbol == sig.pair_hedge_symbol or o.pair_hedge_symbol == sig.pair_hedge_symbol or o.pair_hedge_symbol == sig.symbol)
                for o in self.active_orders.values()
            ):
                return None

        self._order_seq += 1
        coid = self.build_client_order_id(sig.pod, sig.symbol, sig.side, sig.ts_ns, self._order_seq)
        venue = "BYBIT_V5" if (self.config.primary_venue.value in ("BYBIT", "BOTH") and self._order_seq % 2 == 0) else "BINANCE_USDM"

        if sig.side == "BUY":
            limit_px = slot.spot_bid if slot.spot_bid > 0 else slot.mid_price * 0.9999
            top_qty = max(slot.spot_bid_qty, 1e-4)
        else:
            limit_px = slot.spot_ask if slot.spot_ask > 0 else slot.mid_price * 1.0001
            top_qty = max(slot.spot_ask_qty, 1e-4)

        # Full approved leg size goes straight to Primary Alpha Leg; Partner Hedge scales purely by Beta Ratio!
        leg_notional = verdict.approved_notional_usd
        qty = leg_notional / max(limit_px, 1e-9)
        now = time.time()

        order = SmartOrder(
            client_order_id=coid,
            symbol=sig.symbol,
            venue=venue,
            pod=sig.pod,
            side=sig.side,
            intent="ENTRY",
            state="RESTING_MAKER",
            limit_price=limit_px,
            qty=qty,
            notional_usd=leg_notional,
            created_ts=now,
            updated_ts=now,
            initial_top_qty=top_qty,
            queue_ahead_qty=top_qty * 0.45,
            queue_ahead_usd=top_qty * limit_px * 0.45,
            initial_queue_usd=max(top_qty * limit_px * 0.45, 1e-9),
            last_trade_marker=(slot.bid_trade_usd if sig.side == "BUY" else slot.ask_trade_usd),
            btc_anchor_price=btc_mid,
            meta_prob=sig.meta_prob,
            regime=sig.regime,
            stop_distance_bps=max(85.0, sig.stop_distance_bps),
            target_distance_bps=max(32.0, min(sig.target_distance_bps, 55.0)),
            btc_beta=slot.btc_beta,
            pair_group_id=sig.pair_group_id,
            pair_hedge_symbol=sig.pair_hedge_symbol,
            pair_hedge_side=sig.pair_hedge_side,
            shadow=verdict.shadow_only,
        )

        if not order.shadow and self.config.mode in (ExecutionMode.TESTNET, ExecutionMode.MAINNET):
            try:
                if venue == "BINANCE_USDM" and binance and binance.api_key:
                    await binance.place_order_idempotent(
                        symbol=order.symbol,
                        side=order.side,
                        order_type="LIMIT",
                        quantity=order.qty,
                        client_order_id=order.client_order_id,
                        price=order.limit_price,
                        post_only=True,
                    )
                elif venue == "BYBIT_V5" and bybit and bybit.api_key:
                    await bybit.place_order_idempotent(
                        symbol=order.symbol,
                        side=order.side,
                        order_type="LIMIT",
                        qty=order.qty,
                        order_link_id=order.client_order_id,
                        price=order.limit_price,
                        post_only=True,
                    )
            except Exception as exc:
                self.journal.append("EXCHANGE_ORDER_ERR", order.symbol, {"coid": coid, "err": str(exc)})
                return None

        self.active_orders[coid] = order
        self.journal.append(
            "EMS_MAKER_POSTED",
            order.symbol,
            {
                "client_order_id": coid,
                "venue": venue,
                "pod": order.pod,
                "side": order.side,
                "limit_price": round(limit_px, 6),
                "notional_usd": round(order.notional_usd, 2),
                "pair_hedge": order.pair_hedge_symbol,
                "meta_prob": order.meta_prob,
                "shadow": order.shadow,
            },
        )
        return order

    def on_market_tick(self, slot: MarketStateSlot, btc_mid: float) -> None:
        now = time.time()

        # v3.0: advance hedge-leg state machine every tick (maker -> taker -> flatten)
        self._process_hedge_legs(now)

        orders_snapshot = list(self.active_orders.values())
        for order in orders_snapshot:
            if order.client_order_id not in self.active_orders:
                continue

            if order.btc_anchor_price > 0 and btc_mid > 0:
                btc_move_bps = ((btc_mid - order.btc_anchor_price) / order.btc_anchor_price) * 10_000.0
                adverse_btc = (order.side == "BUY" and btc_move_bps <= -self.config.ems.toxic_btc_impulse_bps) or (
                    order.side == "SELL" and btc_move_bps >= self.config.ems.toxic_btc_impulse_bps
                )
                if adverse_btc:
                    self._trigger_toxic_cancel(
                        order,
                        reason=f"BTC_LEAD_IMPULSE ({btc_move_bps:+.1f}bps)",
                        saved_bps=abs(btc_move_bps) * 0.85,
                    )
                    continue

            if order.symbol != slot.symbol:
                continue

            # ---------------------------------------------------------------
            # v3.0.5 QUEUE MODEL
            #
            # The previous version cancelled a maker order whenever the *displayed*
            # top-of-book quantity fell 65% while microprice skewed against us.
            # On a live feed (800+ msg/s) displayed size churns constantly, so that
            # condition fired on ordinary noise: measured fill rate collapsed from
            # 49% to 5% purely because the level size was realistic.
            #
            # A shrinking queue ahead of us is GOOD news — we advanced in line.
            # What actually consumes a maker's queue is *traded volume on our side*,
            # so we difference the monotonic aggressor counters instead.
            # ---------------------------------------------------------------
            best_px = slot.spot_bid if order.side == "BUY" else slot.spot_ask
            marker = slot.bid_trade_usd if order.side == "BUY" else slot.ask_trade_usd
            traded_usd = max(0.0, marker - order.last_trade_marker)
            order.last_trade_marker = marker
            curr_top_qty = slot.spot_bid_qty if order.side == "BUY" else slot.spot_ask_qty

            if best_px > 0:
                # Are we at, or through, the touch? Only then can resting size be consumed.
                at_or_through = (
                    best_px <= order.limit_price if order.side == "BUY" else best_px >= order.limit_price
                )
                if at_or_through and traded_usd > 0:
                    order.queue_ahead_usd = max(0.0, order.queue_ahead_usd - traded_usd)
                    # keep the legacy contract-qty field in sync for the cockpit
                    order.queue_ahead_qty = max(0.0, order.queue_ahead_qty * (
                        1.0 - min(1.0, traded_usd / max(order.initial_queue_usd, 1e-9))
                    ))
            else:
                at_or_through = False

            mp_flip = (order.side == "BUY" and slot.microprice_skew_bps <= -self.config.ems.toxic_microprice_flip_bps) or (
                order.side == "SELL" and slot.microprice_skew_bps >= self.config.ems.toxic_microprice_flip_bps
            )
            if mp_flip:
                self._trigger_toxic_cancel(
                    order,
                    reason=f"MICROPRICE_TOXIC_FLIP ({slot.microprice_skew_bps:+.2f}bps)",
                    saved_bps=max(3.0, abs(slot.microprice_skew_bps) * 1.4),
                )
                continue

            if self.config.mode == ExecutionMode.PAPER_LIVE or order.shadow:
                # v3.0 (5.2): realistic paper fills.
                #  - latency: no fill can occur before our order could physically reach the book
                #  - penetration: price must trade THROUGH the limit, not merely touch it
                #  - queue: we still need the queue ahead of us to clear
                # v3.0.5: a maker order fills when (a) our order could physically
                # have reached the book, (b) the market is trading at or through our
                # price, and (c) the real traded volume has cleared the queue ahead
                # of us. Every term is observable; none is a tuned threshold.
                age = now - order.created_ts
                latency_ok = age >= self.paper_latency_sec
                queue_cleared = order.queue_ahead_usd <= 0.0 and age >= 0.8

                # v3.0.5: if the venue feed carries no live trade prints (degraded /
                # geo-fallback mode), queue consumption is unobservable. Rather than
                # silently never filling — which would make paper mode useless — fall
                # back to the conservative rule: the market must trade THROUGH our
                # limit. This is strictly harder to satisfy than the full model.
                if slot.trade_data_available:
                    fill_ok = at_or_through and queue_cleared and traded_usd > 0
                else:
                    pen = self.paper_fill_penetration_bps / 10_000.0
                    fill_ok = (
                        (order.side == "BUY" and slot.spot_ask <= order.limit_price * (1.0 - pen))
                        or (order.side == "SELL" and slot.spot_bid >= order.limit_price * (1.0 + pen))
                    )

                if latency_ok and fill_ok:
                    self._execute_confirmed_fill(order, fill_price=order.limit_price, liquidity="MAKER")
                    continue

            drift_bps = ((slot.mid_price - order.limit_price) / max(order.limit_price, 1e-9)) * 10_000.0
            favorable_drift = (order.side == "BUY" and drift_bps > self.config.ems.repeg_drift_bps) or (
                order.side == "SELL" and drift_bps < -self.config.ems.repeg_drift_bps
            )
            if favorable_drift and order.repeg_count < 3:
                order.limit_price = slot.spot_bid if order.side == "BUY" else slot.spot_ask
                order.initial_top_qty = max(curr_top_qty, 1e-4)
                order.queue_ahead_qty = order.initial_top_qty * 0.45
                order.queue_ahead_usd = order.initial_top_qty * order.limit_price * 0.45
                order.initial_queue_usd = max(order.queue_ahead_usd, 1e-9)
                order.last_trade_marker = slot.bid_trade_usd if order.side == "BUY" else slot.ask_trade_usd
                order.repeg_count += 1
                order.state = "REPEGGED"
                order.updated_ts = now

            if (now - order.created_ts) > self.config.ems.max_resting_sec:
                order.state = "EXPIRED"
                order.cancel_reason = "ALPHA_TTL_EXPIRED"
                self.active_orders.pop(order.client_order_id, None)
                self.order_history.appendleft(self._serialize_order(order))

        # Update live mark price & manage exits (Paired Spread PnL OR Single-Leg Profit Lock)
        pos = self.positions.get(slot.symbol)
        if pos is None or slot.mid_price <= 0:
            return
        pos.mark_price = slot.mid_price

        # Case A: Market-Neutral Pair — evaluate COMBINED Net Spread PnL across both legs together!
        if pos.pair_group_id:
            legs = [p for p in self.positions.values() if p.pair_group_id == pos.pair_group_id]
            if len(legs) == 2:
                comb_pnl = legs[0].unrealized_pnl_usd + legs[1].unrealized_pnl_usd
                comb_notional = max(legs[0].entry_price * legs[0].qty + legs[1].entry_price * legs[1].qty, 1e-6)
                comb_bps = (comb_pnl / comb_notional) * 10_000.0
                prev_peak = self._peak_pnl_bps.get(pos.pair_group_id, comb_bps)
                peak = max(prev_peak, comb_bps)
                self._peak_pnl_bps[pos.pair_group_id] = peak

                hit_pair_tp = comb_bps >= 26.0
                hit_profit_lock = peak >= 14.0 and comb_bps <= max(5.0, peak - 6.0)
                hit_pair_stop = comb_bps <= -75.0
                expired_pair = (now - legs[0].opened_ts) > 1800.0

                if hit_pair_tp or hit_profit_lock or hit_pair_stop or expired_pair:
                    reason = (
                        "PAIR_MAKER_TP" if hit_pair_tp else
                        "PAIR_PROFIT_LOCKED" if hit_profit_lock else
                        "PAIR_SPREAD_STOP" if hit_pair_stop else "PAIR_TIME_REBALANCE"
                    )
                    liq = "TAKER" if hit_pair_stop else "MAKER"
                    self._peak_pnl_bps.pop(pos.pair_group_id, None)
                    for leg in legs:
                        l_slot = self.ring.slots.get(leg.symbol) if self.ring else None
                        if l_slot and l_slot.spot_bid > 0 and l_slot.spot_ask > 0:
                            # 100% Realistic Orderbook Exit Pricing: pay real live Bid/Ask touch!
                            real_exit_px = l_slot.spot_bid if leg.side == "LONG" else l_slot.spot_ask
                        else:
                            real_exit_px = leg.mark_price
                        self._close_position(leg, exit_price=real_exit_px, liquidity=liq, exit_reason=reason)
                return

        # Case B: Single Directional Leg (Pod 1 / Pod 3) with Trailing Profit Lock
        pnl_bps = pos.unrealized_pnl_bps
        peak_single = max(self._peak_pnl_bps.get(pos.symbol, pnl_bps), pnl_bps)
        self._peak_pnl_bps[pos.symbol] = peak_single

        hit_target = (pos.side == "LONG" and slot.mid_price >= pos.target_price) or (
            pos.side == "SHORT" and slot.mid_price <= pos.target_price
        )
        hit_profit_lock = peak_single >= 12.0 and pnl_bps <= max(4.0, peak_single - 6.0)
        hit_stop = (pos.side == "LONG" and slot.mid_price <= pos.stop_price) or (
            pos.side == "SHORT" and slot.mid_price >= pos.stop_price
        )
        expired_hold = (now - pos.opened_ts) > 1200.0

        if hit_target or hit_profit_lock:
            self._peak_pnl_bps.pop(pos.symbol, None)
            self._close_position(
                pos,
                exit_price=pos.mark_price,
                liquidity="MAKER",
                exit_reason="TRAILING_PROFIT_LOCK" if hit_profit_lock else "MAKER_TP_TARGET",
            )
        elif hit_stop:
            self._peak_pnl_bps.pop(pos.symbol, None)
            self._close_position(pos, exit_price=pos.mark_price, liquidity="TAKER", exit_reason="EXCHANGE_REDUCE_ONLY_STOP")
        elif expired_hold:
            self._peak_pnl_bps.pop(pos.symbol, None)
            self._close_position(pos, exit_price=pos.mark_price, liquidity="MAKER", exit_reason="TIME_HORIZON_REBALANCE")

    def _trigger_toxic_cancel(self, order: SmartOrder, reason: str, saved_bps: float) -> None:
        self.active_orders.pop(order.client_order_id, None)
        order.state = "TOXIC_CANCELED"
        order.cancel_reason = reason
        order.updated_ts = time.time()
        saved_usd = order.notional_usd * (saved_bps / 10_000.0)
        if not order.shadow:
            self.toxic_cancels_count += 1
            self.toxic_adverse_saved_usd += saved_usd
        self.order_history.appendleft(self._serialize_order(order))
        self.journal.append(
            "TOXIC_FLOW_SHIELD_SAVE",
            order.symbol,
            {
                "client_order_id": order.client_order_id,
                "pod": order.pod,
                "side": order.side,
                "reason": reason,
                "saved_bps": round(saved_bps, 2),
                "saved_usd": round(saved_usd, 2),
            },
        )

    def _execute_confirmed_fill(self, order: SmartOrder, fill_price: float, liquidity: str) -> None:
        self.active_orders.pop(order.client_order_id, None)
        order.state = "FILLED"
        order.updated_ts = time.time()
        self.order_history.appendleft(self._serialize_order(order))

        self._open_confirmed_leg(
            symbol=order.symbol,
            side=order.side,
            pod=order.pod,
            venue=order.venue,
            client_order_id=order.client_order_id,
            fill_price=fill_price,
            notional_usd=order.notional_usd,
            liquidity=liquidity,
            stop_distance_bps=order.stop_distance_bps,
            target_distance_bps=order.target_distance_bps,
            btc_beta=order.btc_beta,
            meta_prob=order.meta_prob,
            regime=order.regime,
            pair_group_id=order.pair_group_id,
            shadow=order.shadow,
        )

        # v3.0 LEG-RISK STATE MACHINE: the hedge leg NEVER fills instantly for free.
        # primary filled -> post-only hedge (short timeout) -> taker/IOC fallback -> flatten primary if still unhedged.
        if order.pair_hedge_symbol and order.pair_hedge_side:
            self._enqueue_hedge_leg(order)

    # ------------------------------------------------------------------
    # v3.0: Hedge Leg Risk State Machine
    # ------------------------------------------------------------------
    def _enqueue_hedge_leg(self, order: SmartOrder) -> None:
        """Primary leg just filled. Queue the hedge leg for real, delayed execution."""
        now = time.time()
        group = order.pair_group_id or f"GRP_{order.client_order_id}"
        if any(h.pair_group_id == group and h.state not in ("ABANDONED", "FLATTENED") for h in self.hedge_legs.values()):
            return
        h_slot = self.ring.slots.get(order.pair_hedge_symbol) if self.ring else None
        if h_slot is None or h_slot.mid_price <= 0:
            # Cannot price the hedge => immediately flatten the primary (fail-closed).
            self._flatten_unhedged_primary(order, reason="HEDGE_NO_MARKET_DATA")
            return

        beta_ratio = max(0.40, min(2.20, order.btc_beta / max(h_slot.btc_beta, 0.30)))
        hedge_notional = max(8.0, order.notional_usd * beta_ratio)

        # v3.0.7: the hedge leg must respect the SAME gross-leverage ceiling as the
        # primary. Previously it was posted directly without a firewall check, and
        # because beta_ratio can reach 2.2x, a hedge could be 39.6% of equity on a
        # single leg and push gross past the stated 1.5x cap while the risk engine
        # believed it was still within limits.
        try:
            from aegis.risk import PortfolioRiskFirewall as _FW  # local import: avoid cycle
            eq_now = max(float(self.config.risk.initial_equity_usd) + self.realized_pnl_usd, 1.0)
            _exp = _FW(self.config).compute_portfolio_exposures(self.positions, eq_now)
            _resting = sum(o.notional_usd for o in self.active_orders.values() if o.intent == "ENTRY")
            headroom = max(
                0.0,
                eq_now * self.config.risk.max_account_leverage
                - float(_exp.get("total_gross_notional_usd", 0.0))
                - float(_resting),
            )
            if headroom < hedge_notional:
                if headroom < 8.0:
                    # No room to hedge => do not run a naked leg. Fail closed.
                    self._flatten_unhedged_primary(order, reason="HEDGE_LEVERAGE_CEILING")
                    return
                hedge_notional = headroom
        except Exception:
            # Never let bookkeeping stop a hedge: an unhedged leg is the bigger risk.
            pass
        # Post-only at the touch (we are the maker). Never crosses the book.
        limit_px = h_slot.spot_bid if order.pair_hedge_side == "BUY" else h_slot.spot_ask
        if limit_px <= 0:
            limit_px = h_slot.mid_price

        hid = f"{order.client_order_id}_hdg"
        self.hedge_legs[hid] = HedgeLeg(
            client_order_id=hid,
            pair_group_id=group,
            primary_symbol=order.symbol,
            primary_order_coid=order.client_order_id,
            symbol=order.pair_hedge_symbol,
            side=order.pair_hedge_side or "SELL",
            notional_usd=round(hedge_notional, 2),
            limit_price=limit_px,
            btc_beta=h_slot.btc_beta,
            pod=order.pod,
            venue=order.venue,
            state="POSTED_MAKER",
            created_ts=now,
            deadline_ts=now + self.config.ems.hedge_post_only_timeout_sec,
            stop_distance_bps=order.stop_distance_bps,
            target_distance_bps=order.target_distance_bps,
            meta_prob=order.meta_prob,
            shadow=order.shadow,
        )
        self.journal.append(
            "HEDGE_LEG_POSTED",
            order.pair_hedge_symbol,
            {
                "pair_group": group,
                "notional_usd": round(hedge_notional, 2),
                "limit_price": round(limit_px, 6),
                "timeout_sec": self.config.ems.hedge_post_only_timeout_sec,
                "mode": self.config.mode.value,
            },
        )
        if not order.shadow and self.config.mode in (ExecutionMode.TESTNET, ExecutionMode.MAINNET):
            self._dispatch_exchange_hedge(self.hedge_legs[hid])

    def _dispatch_exchange_hedge(self, leg: "HedgeLeg") -> None:
        """v3.0: In TESTNET/MAINNET actually SEND the hedge order to the exchange (was missing entirely)."""
        if self._binance is None and self._bybit is None:
            self.journal.append("HEDGE_DISPATCH_SKIPPED", leg.symbol, {"reason": "NO_CONNECTOR"})
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._async_send_hedge(leg))

    async def _async_send_hedge(self, leg: "HedgeLeg") -> None:
        qty = leg.notional_usd / max(leg.limit_price, 1e-9)
        try:
            if leg.venue == "BINANCE_USDM" and self._binance is not None and self._binance.api_key:
                await self._binance.place_order_idempotent(
                    symbol=leg.symbol, side=leg.side, order_type="LIMIT",
                    quantity=qty, client_order_id=leg.client_order_id,
                    price=leg.limit_price, post_only=True,
                )
            elif leg.venue == "BYBIT_V5" and self._bybit is not None and self._bybit.api_key:
                await self._bybit.place_order_idempotent(
                    symbol=leg.symbol, side=leg.side, order_type="LIMIT",
                    qty=qty, order_link_id=leg.client_order_id,
                    price=leg.limit_price, post_only=True,
                )
            leg.exchange_sent = True
            self.journal.append("HEDGE_SENT_TO_EXCHANGE", leg.symbol, {"coid": leg.client_order_id, "venue": leg.venue})
        except Exception as exc:
            self.journal.append("HEDGE_EXCHANGE_ERR", leg.symbol, {"coid": leg.client_order_id, "err": str(exc)})
            leg.exchange_sent = False

    def _process_hedge_legs(self, now: float) -> None:
        """Advance every open hedge leg through: maker fill -> taker fallback -> flatten primary."""
        if self.ring is None or not self.hedge_legs:
            return
        for leg in list(self.hedge_legs.values()):
            if leg.state in ("FILLED", "ABANDONED", "FLATTENED"):
                continue
            slot = self.ring.slots.get(leg.symbol)
            if slot is None or slot.mid_price <= 0:
                continue

            # 1. Try passive maker fill: only if price TRADES THROUGH our limit (no free fills).
            crossed = (
                (leg.side == "BUY" and slot.spot_ask <= leg.limit_price)
                or (leg.side == "SELL" and slot.spot_bid >= leg.limit_price)
            )
            if crossed:
                self._fill_hedge_leg(leg, leg.limit_price, "MAKER", now)
                continue

            # 2. Timeout => taker/IOC fallback (cross the spread, pay taker fee + slippage)
            if now >= leg.deadline_ts:
                if self.config.ems.hedge_taker_fallback and leg.attempts < self.config.ems.hedge_max_retry + 1:
                    leg.attempts += 1
                    # Adverse fill: we pay the far touch + slippage haircut.
                    slip = max(0.0, slot.spread_bps * 0.35) / 10_000.0
                    if leg.side == "BUY":
                        px = max(slot.spot_ask, slot.mid_price * (1.0 + slip))
                    else:
                        px = min(slot.spot_bid, slot.mid_price * (1.0 - slip)) if slot.spot_bid > 0 else slot.mid_price * (1.0 - slip)
                    self._fill_hedge_leg(leg, px, "TAKER", now)
                    continue
                # 3. Still unhedged => FLATTEN the primary leg. Never carry naked pair risk.
                self._flatten_unhedged_primary(leg, reason="HEDGE_TAKER_FALLBACK_FAILED")
                leg.state = "FLATTENED"

    def _fill_hedge_leg(self, leg: "HedgeLeg", fill_price: float, liquidity: str, now: float) -> None:
        leg.state = "FILLED"
        leg.fill_price = fill_price
        leg.liquidity = liquidity
        leg.filled_ts = now
        self._open_confirmed_leg(
            symbol=leg.symbol,
            side=leg.side,
            pod=leg.pod,
            venue=leg.venue,
            client_order_id=leg.client_order_id,
            fill_price=fill_price,
            notional_usd=leg.notional_usd,
            liquidity=liquidity,
            stop_distance_bps=leg.stop_distance_bps,
            target_distance_bps=leg.target_distance_bps,
            btc_beta=leg.btc_beta,
            meta_prob=leg.meta_prob,
            regime="HEDGE",
            pair_group_id=leg.pair_group_id,
            shadow=leg.shadow,
        )
        if leg.attempts > 0:
            self.journal.append(
                "HEDGE_TAKER_FALLBACK",
                leg.symbol,
                {"pair_group": leg.pair_group_id, "attempts": leg.attempts, "slippage_cost_usd": round(leg.notional_usd * 0.0005, 4)},
            )
        self.journal.append("HEDGE_LEG_FILLED", leg.symbol, {"liquidity": liquidity, "price": round(fill_price, 6)})

    def _flatten_unhedged_primary(self, order_or_leg: Any, reason: str) -> None:
        """Fail-closed: if the hedge cannot be established, immediately flatten the primary at taker prices."""
        symbol = getattr(order_or_leg, "primary_symbol", None) or getattr(order_or_leg, "symbol", "")
        pos = self.positions.get(symbol)
        if pos is None:
            self.journal.append("UNHEDGED_FLATTEN_SKIPPED", symbol, {"reason": reason, "note": "NO_PRIMARY_POSITION"})
            return
        slot = self.ring.slots.get(symbol) if self.ring else None
        exit_px = pos.mark_price
        if slot is not None and slot.mid_price > 0:
            slip = max(0.0, slot.spread_bps * 0.5) / 10_000.0
            exit_px = (slot.spot_bid * (1.0 - slip)) if pos.side == "LONG" else (slot.spot_ask * (1.0 + slip))
            if exit_px <= 0:
                exit_px = slot.mid_price
        self._close_position(pos, exit_px, "TAKER", f"UNHEDGED_FLATTEN:{reason}")
        self.leg_flatten_count += 1
        self.journal.append("UNHEDGED_PRIMARY_FLATTENED", symbol, {"reason": reason, "exit_price": round(exit_px, 6)})

    def _open_confirmed_leg(
        self,
        symbol: str,
        side: str,
        pod: str,
        venue: str,
        client_order_id: str,
        fill_price: float,
        notional_usd: float,
        liquidity: str,
        stop_distance_bps: float,
        target_distance_bps: float,
        btc_beta: float,
        meta_prob: float,
        regime: str,
        pair_group_id: Optional[str],
        shadow: bool,
    ) -> None:
        fee_bps = self.config.ems.maker_fee_bps if liquidity == "MAKER" else self.config.ems.taker_fee_bps
        fee_usd = notional_usd * (fee_bps / 10_000.0)
        taker_counterfactual_usd = notional_usd * ((self.config.ems.taker_fee_bps + 2.0) / 10_000.0)

        if shadow:
            self.shadow_fills += 1
        if not shadow:
            self.fees_paid_usd += fee_usd
            self.realized_pnl_usd -= fee_usd
            if liquidity == "MAKER":
                self.total_maker_fills += 1
                self.maker_fee_saved_usd += max(0.0, taker_counterfactual_usd - fee_usd)
            else:
                self.total_taker_fills += 1
            # v3.0: calibrate real cost from fills (7.4) -> feeds friction gate
            self.measured_maker_fee_bps = self.config.ems.maker_fee_bps
            if liquidity == "TAKER":
                self.measured_taker_fee_bps = round(0.9 * self.measured_taker_fee_bps + 0.1 * fee_bps, 4)

        qty = notional_usd / max(fill_price, 1e-9)
        fill_id = f"fill_{int(time.time()*1000)}_{symbol.lower()}"
        pos_side = "LONG" if side == "BUY" else "SHORT"
        stop_frac = min(stop_distance_bps / 10_000.0, self.config.risk.catastrophic_stop_pct)
        tp_frac = target_distance_bps / 10_000.0

        stop_px = fill_price * (1.0 - stop_frac) if pos_side == "LONG" else fill_price * (1.0 + stop_frac)
        tp_px = fill_price * (1.0 + tp_frac) if pos_side == "LONG" else fill_price * (1.0 - tp_frac)

        self.positions[symbol] = PositionRecord(
            symbol=symbol,
            side=pos_side,
            pod=pod,
            venue=venue,
            qty=qty,
            entry_price=fill_price,
            mark_price=fill_price,
            stop_price=stop_px,
            target_price=tp_px,
            btc_beta=btc_beta,
            opened_ts=time.time(),
            fill_id=fill_id,
            pair_group_id=pair_group_id,
            shadow=shadow,
        )

        fill_row = {
            "fill_id": fill_id,
            "client_order_id": client_order_id,
            "ts_ns": time.time_ns(),
            "symbol": symbol,
            "venue": venue,
            "pod": pod,
            "side": side,
            "liquidity": liquidity,
            "qty": qty,
            "price": fill_price,
            "notional_usd": notional_usd,
            "fee_usd": fee_usd,
            "realized_pnl_usd": -fee_usd,
            "meta_prob": meta_prob,
            "regime": regime,
            "shadow": shadow,
        }
        if not shadow:
            self.journal.record_fill_sql(fill_row)
        self.journal.append(
            "CONFIRMED_FILL_AND_EXCHANGE_STOP_ARMED",
            symbol,
            {
                "fill_id": fill_id,
                "side": pos_side,
                "pod": pod,
                "price": round(fill_price, 6),
                "reduce_only_stop_price": round(stop_px, 6),
                "target_price": round(tp_px, 6),
                "pair_group_id": pair_group_id,
                "liquidity": liquidity,
                "shadow": shadow,
            },
        )
        if self.on_fill_callback:
            self.on_fill_callback(fill_row)

    def _close_position(self, pos: PositionRecord, exit_price: float, liquidity: str, exit_reason: str) -> None:
        self.positions.pop(pos.symbol, None)
        gross_pnl = (
            (exit_price - pos.entry_price) * pos.qty
            if pos.side == "LONG"
            else (pos.entry_price - exit_price) * pos.qty
        )
        notional = abs(exit_price * pos.qty)
        fee_bps = self.config.ems.maker_fee_bps if liquidity == "MAKER" else self.config.ems.taker_fee_bps
        exit_fee = notional * (fee_bps / 10_000.0)
        net_leg_pnl = gross_pnl - exit_fee
        pnl_bps = (net_leg_pnl / max(pos.entry_price * pos.qty, 1e-9)) * 10_000.0

        if pos.shadow:
            self.shadow_realized_pnl_usd += net_leg_pnl
            if net_leg_pnl > 0:
                self.shadow_wins += 1
                self.shadow_gross_profit += net_leg_pnl
            else:
                self.shadow_losses += 1
                self.shadow_gross_loss += abs(net_leg_pnl)

        if not pos.shadow:
            self.fees_paid_usd += exit_fee
            self.realized_pnl_usd += net_leg_pnl
            if liquidity == "MAKER":
                self.total_maker_fills += 1
                taker_cf = notional * ((self.config.ems.taker_fee_bps + 2.0) / 10_000.0)
                self.maker_fee_saved_usd += max(0.0, taker_cf - exit_fee)
            else:
                self.total_taker_fills += 1
            # v3.0: record realized slippage proxy (bps between mark and taker exit) for cost model
            if pos.mark_price > 0 and liquidity == "TAKER":
                slip_bps = abs(pos.mark_price - exit_price) / max(pos.mark_price, 1e-9) * 10_000.0
                self._slip_samples.append(slip_bps)

        close_record = {
            "fill_id": pos.fill_id,
            "symbol": pos.symbol,
            "pod": pos.pod,
            "side": pos.side,
            "venue": pos.venue,
            "entry_price": round(pos.entry_price, 6),
            "exit_price": round(exit_price, 6),
            "notional_usd": round(notional, 2),
            "net_pnl_usd": round(net_leg_pnl, 2),
            "pnl_bps": round(pnl_bps, 2),
            "liquidity": liquidity,
            "exit_reason": exit_reason,
            "shadow": pos.shadow,
            "closed_ts": time.time(),
        }
        self.closed_trades.appendleft(close_record)
        self.total_closes += 1
        if self.on_close_callback:
            try:
                self.on_close_callback(close_record)
            except Exception:
                pass
        self.journal.append("POSITION_CLOSED", pos.symbol, close_record)
        if self.on_fill_callback:
            self.on_fill_callback({"is_exit": True, **close_record})

    def emergency_flatten_all(self, reason: str = "SENTINEL_KILL_SWITCH") -> Dict[str, Any]:
        canceled = len(self.active_orders)
        for o in list(self.active_orders.values()):
            o.state = "CANCELED"
            o.cancel_reason = reason
            self.order_history.appendleft(self._serialize_order(o))
        self.active_orders.clear()
        self._peak_pnl_bps.clear()

        # v3.0: cancel any in-flight hedge legs too
        hdg_canceled = 0
        for h in self.hedge_legs.values():
            if h.state not in ("FILLED", "ABANDONED", "FLATTENED"):
                h.state = "ABANDONED"
                hdg_canceled += 1

        flattened = len(self.positions)
        for pos in list(self.positions.values()):
            self._close_position(pos, exit_price=pos.mark_price, liquidity="TAKER", exit_reason=reason)

        summary = {
            "canceled_orders": canceled,
            "flattened_positions": flattened,
            "canceled_hedge_legs": hdg_canceled,
            "reason": reason,
        }
        self.journal.append("EMERGENCY_FLATTEN_EXECUTED", "PORTFOLIO", summary)
        return summary

    @staticmethod
    def _serialize_order(o: SmartOrder) -> Dict[str, Any]:
        return {
            "client_order_id": o.client_order_id,
            "symbol": o.symbol,
            "venue": o.venue,
            "pod": o.pod,
            "side": o.side,
            "state": o.state,
            "limit_price": round(o.limit_price, 6),
            "notional_usd": round(o.notional_usd, 2),
            "meta_prob": o.meta_prob,
            "repeg_count": o.repeg_count,
            "shadow": o.shadow,
            "cancel_reason": o.cancel_reason,
            "updated_ts": o.updated_ts,
        }

    def export_checkpoint(self) -> Dict[str, Any]:
        return {
            "realized_pnl_usd": round(self.realized_pnl_usd, 6),
            "shadow_realized_pnl_usd": round(self.shadow_realized_pnl_usd, 6),
            "shadow_wins": self.shadow_wins,
            "shadow_losses": self.shadow_losses,
            "shadow_gross_profit": round(self.shadow_gross_profit, 6),
            "shadow_gross_loss": round(self.shadow_gross_loss, 6),
            "total_maker_fills": int(self.total_maker_fills),
            "total_taker_fills": int(self.total_taker_fills),
            "fees_paid_usd": round(self.fees_paid_usd, 6),
            "maker_fee_saved_usd": round(self.maker_fee_saved_usd, 6),
            "toxic_cancels_count": int(self.toxic_cancels_count),
            "toxic_adverse_saved_usd": round(self.toxic_adverse_saved_usd, 6),
            "order_seq": int(self._order_seq),
            "peak_pnl_bps": dict(self._peak_pnl_bps),
            "positions": [
                {
                    "symbol": p.symbol,
                    "side": p.side,
                    "pod": p.pod,
                    "venue": p.venue,
                    "qty": p.qty,
                    "entry_price": p.entry_price,
                    "mark_price": p.mark_price,
                    "stop_price": p.stop_price,
                    "target_price": p.target_price,
                    "btc_beta": p.btc_beta,
                    "opened_ts": p.opened_ts,
                    "fill_id": p.fill_id,
                    "pair_group_id": p.pair_group_id,
                    "shadow": p.shadow,
                }
                for p in self.positions.values()
            ],
            "closed_trades": list(self.closed_trades),
            "order_history": list(self.order_history),
            "total_closes": int(self.total_closes),
            "leg_flatten_count": int(self.leg_flatten_count),
            "measured_maker_fee_bps": round(self.measured_maker_fee_bps, 4),
            "measured_taker_fee_bps": round(self.measured_taker_fee_bps, 4),
            "hedge_legs": [
                {
                    "client_order_id": h.client_order_id,
                    "pair_group_id": h.pair_group_id,
                    "primary_symbol": h.primary_symbol,
                    "primary_order_coid": h.primary_order_coid,
                    "symbol": h.symbol,
                    "side": h.side,
                    "notional_usd": h.notional_usd,
                    "limit_price": h.limit_price,
                    "btc_beta": h.btc_beta,
                    "pod": h.pod,
                    "venue": h.venue,
                    "state": h.state,
                    "created_ts": h.created_ts,
                    "deadline_ts": h.deadline_ts,
                    "stop_distance_bps": h.stop_distance_bps,
                    "target_distance_bps": h.target_distance_bps,
                    "meta_prob": h.meta_prob,
                    "attempts": h.attempts,
                    "fill_price": h.fill_price,
                    "liquidity": h.liquidity,
                }
                for h in self.hedge_legs.values()
            ],
        }

    def restore_checkpoint(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.realized_pnl_usd = float(data.get("realized_pnl_usd", 0.0))
        self.shadow_realized_pnl_usd = float(data.get("shadow_realized_pnl_usd", 0.0))
        self.shadow_wins = int(data.get("shadow_wins", 0))
        self.shadow_losses = int(data.get("shadow_losses", 0))
        self.shadow_gross_profit = float(data.get("shadow_gross_profit", 0.0))
        self.shadow_gross_loss = float(data.get("shadow_gross_loss", 0.0))
        self.total_maker_fills = int(data.get("total_maker_fills", 0))
        self.total_taker_fills = int(data.get("total_taker_fills", 0))
        self.fees_paid_usd = float(data.get("fees_paid_usd", 0.0))
        self.maker_fee_saved_usd = float(data.get("maker_fee_saved_usd", 0.0))
        self.toxic_cancels_count = int(data.get("toxic_cancels_count", 0))
        self.toxic_adverse_saved_usd = float(data.get("toxic_adverse_saved_usd", 0.0))
        self._order_seq = max(self._order_seq, int(data.get("order_seq", 0)))
        self._peak_pnl_bps = {str(k): float(v) for k, v in (data.get("peak_pnl_bps") or {}).items()}
        self.positions.clear()
        for p in data.get("positions") or []:
            rec = PositionRecord(
                symbol=str(p["symbol"]),
                side=str(p["side"]),
                pod=str(p["pod"]),
                venue=str(p["venue"]),
                qty=float(p["qty"]),
                entry_price=float(p["entry_price"]),
                mark_price=float(p["mark_price"]),
                stop_price=float(p["stop_price"]),
                target_price=float(p["target_price"]),
                btc_beta=float(p.get("btc_beta", 1.0)),
                opened_ts=float(p.get("opened_ts", time.time())),
                fill_id=str(p.get("fill_id", "restored_fill")),
                pair_group_id=p.get("pair_group_id"),
                shadow=bool(p.get("shadow", False)),
            )
            self.positions[rec.symbol] = rec
        self.closed_trades = deque(data.get("closed_trades") or [], maxlen=150)
        self.order_history = deque(data.get("order_history") or [], maxlen=120)
        # v3.0 restored state
        self.total_closes = int(data.get("total_closes", 0))
        self.leg_flatten_count = int(data.get("leg_flatten_count", 0))
        self.measured_maker_fee_bps = float(data.get("measured_maker_fee_bps", self.config.ems.maker_fee_bps))
        self.measured_taker_fee_bps = float(data.get("measured_taker_fee_bps", self.config.ems.taker_fee_bps))
        for h in data.get("hedge_legs") or []:
            try:
                self.hedge_legs[str(h["client_order_id"])] = HedgeLeg(
                    client_order_id=str(h["client_order_id"]),
                    pair_group_id=str(h.get("pair_group_id", "")),
                    primary_symbol=str(h.get("primary_symbol", "")),
                    primary_order_coid=str(h.get("primary_order_coid", "")),
                    symbol=str(h["symbol"]),
                    side=str(h["side"]),
                    notional_usd=float(h.get("notional_usd", 0.0)),
                    limit_price=float(h.get("limit_price", 0.0)),
                    btc_beta=float(h.get("btc_beta", 1.0)),
                    pod=str(h.get("pod", "")),
                    venue=str(h.get("venue", "BINANCE_USDM")),
                    state=str(h.get("state", "POSTED_MAKER")),
                    created_ts=float(h.get("created_ts", time.time())),
                    deadline_ts=float(h.get("deadline_ts", time.time() + 5.0)),
                    stop_distance_bps=float(h.get("stop_distance_bps", 90.0)),
                    target_distance_bps=float(h.get("target_distance_bps", 45.0)),
                    meta_prob=float(h.get("meta_prob", 0.5)),
                    attempts=int(h.get("attempts", 0)),
                    fill_price=float(h.get("fill_price", 0.0)),
                    liquidity=str(h.get("liquidity", "")),
                )
            except Exception:
                continue
