from __future__ import annotations

import asyncio
import hmac
import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from typing import Any, Deque, Dict, List, Optional, Set
import aiohttp
from aiohttp import web

from aegis.backtester import WalkForwardBacktester
from aegis.brain import HierarchicalBrain
from aegis.config import BASE_DIR, EngineConfig, ExecutionMode, JOURNAL_DIR, UI_DIR
from aegis.ems import SmartExecutionEngine
from aegis.journal import ConflatingMemoryRing, EventJournal, MarketStateSlot
from aegis.risk import PortfolioRiskFirewall
from aegis.sensory import SensoryCortex
from aegis.telemetry import MarkoutAndShadowTelemetry

VERSION_TAG = "2.8"


class AegisQuantEngine:
    """
    Master Event-Sourced Orchestrator uniting all 7 Institutional Pillars
    inside a single zero-GC-spike async process + independent Sentinel OS daemon.
    Cloud 24/7 Ready (v2.5): Instant non-blocking boot, PIN guard, Gzip WS, & Checkpoint Sync.
    """

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        # Clear stale killswitch lock on fresh clean boot unless explicitly armed
        if self.config.killswitch_path.exists():
            self.config.killswitch_path.unlink(missing_ok=True)

        self.ring = ConflatingMemoryRing()
        self.journal = EventJournal(JOURNAL_DIR, self.config.sqlite_path)
        self.brain = HierarchicalBrain(self.config)
        self.risk = PortfolioRiskFirewall(self.config)
        self.telemetry = MarkoutAndShadowTelemetry(self.ring, self.journal)
        self.ems = SmartExecutionEngine(
            self.config,
            self.journal,
            on_fill_callback=lambda ev: self.telemetry.on_fill_event(ev, self.brain.pod_shadow_mode),
            ring=self.ring,
        )
        self.sensory = SensoryCortex(
            self.config,
            self.ring,
            self.journal,
            on_book_tick=self._on_hot_market_tick,
        )
        self.backtester = WalkForwardBacktester(meta_labeler=self.brain.meta_labeler)

        self.stop_event = asyncio.Event()
        self.ws_clients: Set[web.WebSocketResponse] = set()
        self.signal_feed: Deque[Dict[str, Any]] = deque(maxlen=80)
        self.equity_history: Deque[Dict[str, Any]] = deque(maxlen=360)
        self.high_water_24h: float = self.config.risk.initial_equity_usd
        self.cached_backtest: Optional[Dict[str, Any]] = None
        self._sentinel_proc: Optional[subprocess.Popen[Any]] = None
        self._loop_tasks: list[asyncio.Task[Any]] = []
        self._boot_task: Optional[asyncio.Task[Any]] = None
        self.started_ts: float = time.time()

    def verify_pin(self, provided_pin: str) -> bool:
        expected = (self.config.admin_pin or "").strip()
        if not expected:
            return True
        return hmac.compare_digest(expected.encode("utf-8"), (provided_pin or "").strip().encode("utf-8"))

    def export_state_bundle(self) -> Dict[str, Any]:
        return {
            "version": VERSION_TAG,
            "saved_ts": time.time(),
            "mode": self.config.mode.value,
            "initial_equity_usd": round(self.config.risk.initial_equity_usd, 2),
            "high_water_24h": round(self.high_water_24h, 4),
            "pod_weights": dict(self.config.pod_weights),
            "pod_shadow_mode": dict(self.brain.pod_shadow_mode),
            "equity_history": list(self.equity_history),
            "ems": self.ems.export_checkpoint(),
        }

    def restore_state_bundle(self, bundle: Dict[str, Any]) -> None:
        if not isinstance(bundle, dict):
            return
        if "initial_equity_usd" in bundle:
            self.config.risk.initial_equity_usd = max(50.0, float(bundle["initial_equity_usd"]))
        if "ems" in bundle and isinstance(bundle["ems"], dict):
            self.ems.restore_checkpoint(bundle["ems"])
        if "high_water_24h" in bundle:
            self.high_water_24h = max(float(bundle["high_water_24h"]), self.current_equity_usd)
        if "pod_weights" in bundle and isinstance(bundle["pod_weights"], dict):
            for k, v in bundle["pod_weights"].items():
                if k in self.config.pod_weights:
                    self.config.pod_weights[k] = float(v)
        if "pod_shadow_mode" in bundle and isinstance(bundle["pod_shadow_mode"], dict):
            for k, v in bundle["pod_shadow_mode"].items():
                if k in self.brain.pod_shadow_mode:
                    self.brain.pod_shadow_mode[k] = bool(v)
        if "equity_history" in bundle and isinstance(bundle["equity_history"], list):
            self.equity_history = deque(bundle["equity_history"], maxlen=360)

    async def save_cloud_checkpoint(self) -> None:
        bundle = self.export_state_bundle()
        raw = json.dumps(bundle)
        try:
            self.config.checkpoint_path.write_text(raw, encoding="utf-8")
        except Exception:
            pass
        if self.config.upstash_redis_url and self.config.upstash_redis_token:
            url = f"{self.config.upstash_redis_url.rstrip('/')}/set/aegis_quant_v25_state"
            headers = {"Authorization": f"Bearer {self.config.upstash_redis_token}"}
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4)) as sess:
                    await sess.post(url, data=raw.encode("utf-8"), headers=headers)
            except Exception:
                pass

    async def load_cloud_checkpoint_on_boot(self) -> None:
        # 1. Prefer remote cloud Redis KV if configured (survives ephemeral free cloud container redeploys!)
        if self.config.upstash_redis_url and self.config.upstash_redis_token:
            url = f"{self.config.upstash_redis_url.rstrip('/')}/get/aegis_quant_v25_state"
            headers = {"Authorization": f"Bearer {self.config.upstash_redis_token}"}
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4)) as sess:
                    async with sess.get(url, headers=headers) as resp:
                        if resp.status == 200:
                            payload = await resp.json()
                            res_str = payload.get("result")
                            if isinstance(res_str, str) and res_str:
                                self.restore_state_bundle(json.loads(res_str))
                                return
            except Exception:
                pass

        # 2. Fallback to local disk checkpoint
        if self.config.checkpoint_path.exists():
            try:
                self.restore_state_bundle(json.loads(self.config.checkpoint_path.read_text(encoding="utf-8")))
            except Exception:
                pass

    def _on_hot_market_tick(self, slot: MarketStateSlot) -> None:
        btc_slot = self.ring.slots.get("BTCUSDT")
        btc_mid = btc_slot.mid_price if btc_slot else 0.0
        self.ems.on_market_tick(slot, btc_mid)

    @property
    def current_equity_usd(self) -> float:
        exp = self.risk.compute_portfolio_exposures(self.ems.positions, self.config.risk.initial_equity_usd)
        return self.config.risk.initial_equity_usd + self.ems.realized_pnl_usd + exp["unrealized_pnl_usd"]

    async def start_background_services(self) -> None:
        # 0. Restore prior cloud/local paper trading state if available
        await self.load_cloud_checkpoint_on_boot()

        # 1. Boot Sensory Cortex + Cross-Exchange WebSocket Mesh (Pillar 1)
        await self.sensory.start(self.stop_event)

        # 2. Write fresh heartbeat & start loops immediately so live trading never waits on historical backtest
        self.config.killswitch_path.unlink(missing_ok=True)
        self.config.heartbeat_path.write_text(
            json.dumps(
                {
                    "ts": time.time(),
                    "equity_usd": round(self.current_equity_usd, 2),
                    "high_water_24h": round(self.high_water_24h, 2),
                    "open_positions": len(self.ems.positions),
                    "resting_orders": len(self.ems.active_orders),
                    "mode": self.config.mode.value,
                }
            ),
            encoding="utf-8",
        )

        self._loop_tasks = [
            asyncio.create_task(self._decision_loop()),
            asyncio.create_task(self._telemetry_and_broadcast_loop()),
        ]

        # 3. Warm Walk-Forward Backtest non-blockingly first so fractional vCPU startup never stalls Sentinel
        try:
            self.cached_backtest = await self.backtester.run_comparison(
                initial_capital=self.config.risk.initial_equity_usd,
                maker_fee_bps=self.config.ems.maker_fee_bps,
                taker_fee_bps=self.config.ems.taker_fee_bps,
                meta_threshold=self.config.meta_prob_threshold,
            )
        except Exception:
            pass

        # 4. Refresh heartbeat timestamp & launch independent Out-of-Band Sentinel OS daemon (Pillar 6)
        self.config.killswitch_path.unlink(missing_ok=True)
        self.config.heartbeat_path.write_text(
            json.dumps(
                {
                    "ts": time.time(),
                    "equity_usd": round(self.current_equity_usd, 2),
                    "high_water_24h": round(self.high_water_24h, 2),
                    "open_positions": len(self.ems.positions),
                    "resting_orders": len(self.ems.active_orders),
                    "mode": self.config.mode.value,
                }
            ),
            encoding="utf-8",
        )
        sentinel_script = BASE_DIR / "run_sentinel.py"
        if sentinel_script.exists():
            self._sentinel_proc = subprocess.Popen(
                [sys.executable, str(sentinel_script)],
                cwd=str(BASE_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    async def shutdown(self) -> None:
        self.stop_event.set()
        await self.save_cloud_checkpoint()
        if self._boot_task and not self._boot_task.done():
            self._boot_task.cancel()
        for t in self._loop_tasks:
            t.cancel()
        if self._sentinel_proc and self._sentinel_proc.poll() is None:
            self._sentinel_proc.terminate()
        await self.sensory.stop()
        self.journal.close()

    async def _decision_loop(self) -> None:
        interval = max(0.25, self.config.decision_interval_ms / 1000.0)
        while not self.stop_event.is_set():
            await asyncio.sleep(interval)
            dirty_slots = self.ring.read_coherent_snapshot()
            if not dirty_slots:
                continue

            # Pass the FULL 20-coin universe snapshot coherently so BTC Beta,hurst & Cross-Sectional Z-scores
            # ALWAYS evaluate across all 20 liquid majors simultaneously (not just dirty ticks)!
            universe_syms = self.sensory.universe or list(self.ring.slots.keys())
            slots = [self.ring.slots[s] for s in universe_syms if s in self.ring.slots]
            if not slots:
                continue

            open_syms = set(self.ems.positions.keys()) | {
                o.symbol for o in self.ems.active_orders.values() if o.intent == "ENTRY"
            }
            signals = self.brain.evaluate(slots, open_syms, equity_usd=self.current_equity_usd)
            btc_slot = self.ring.slots.get("BTCUSDT")
            btc_mid = btc_slot.mid_price if btc_slot else 0.0

            for sig in signals:
                slot = self.ring.slots.get(sig.symbol)
                if slot is None:
                    continue
                eq = self.current_equity_usd
                self.high_water_24h = max(self.high_water_24h, eq)
                is_shadow = self.brain.pod_shadow_mode.get(sig.pod, False)
                verdict = self.risk.evaluate_signal(
                    sig=sig,
                    slot=slot,
                    positions=self.ems.positions,
                    equity_usd=eq,
                    high_water_24h=self.high_water_24h,
                    resting_notional_usd=self.ems.resting_notional_usd,
                    pod_is_shadow=is_shadow,
                )

                entry_row = {
                    **asdict(sig),
                    "approved": verdict.approved,
                    "shadow_only": verdict.shadow_only,
                    "approved_notional_usd": verdict.approved_notional_usd,
                    "risk_reason": verdict.reason,
                    "friction_bps": verdict.estimated_friction_bps,
                }
                self.signal_feed.appendleft(entry_row)

                if verdict.approved:
                    await self.ems.submit_approved_signal(
                        sig=sig,
                        verdict=verdict,
                        slot=slot,
                        btc_mid=btc_mid,
                        binance=self.sensory.binance,
                        bybit=self.sensory.bybit,
                    )

    async def _telemetry_and_broadcast_loop(self) -> None:
        tick_idx = 0
        while not self.stop_event.is_set():
            await asyncio.sleep(0.5)
            tick_idx += 1
            self.telemetry.tick_markouts()

            now = time.time()
            eq = self.current_equity_usd
            self.high_water_24h = max(self.high_water_24h, eq)

            # Write atomic heartbeat & broadcast compressed WS snapshot every 1.0s (saves ~8x cloud egress!)
            if tick_idx % 2 == 0:
                hb = {
                    "ts": now,
                    "equity_usd": round(eq, 2),
                    "high_water_24h": round(self.high_water_24h, 2),
                    "open_positions": len(self.ems.positions),
                    "resting_orders": len(self.ems.active_orders),
                    "mode": self.config.mode.value,
                }
                self.config.heartbeat_path.write_text(json.dumps(hb), encoding="utf-8")
                self.equity_history.append({"ts": round(now, 1), "equity": round(eq, 2)})

                if self.ws_clients:
                    snap = self.build_cockpit_snapshot()
                    payload = json.dumps({"type": "STATE_SNAPSHOT", "data": snap})
                    dead: List[web.WebSocketResponse] = []
                    for ws in list(self.ws_clients):
                        try:
                            await ws.send_str(payload)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        self.ws_clients.discard(ws)

            if tick_idx % 10 == 0:
                exp = self.risk.compute_portfolio_exposures(self.ems.positions, eq)
                self.journal.record_risk_snapshot(
                    {
                        "ts_sec": now,
                        "equity_usd": eq,
                        "high_water_24h": self.high_water_24h,
                        "drawdown_24h_pct": max(0.0, (self.high_water_24h - eq) / max(self.high_water_24h, 1.0)),
                        "gross_notional_usd": exp["gross_notional_usd"],
                        "net_btc_beta_pct": exp["net_btc_beta_pct"],
                        "open_positions": len(self.ems.positions),
                        "resting_orders": len(self.ems.active_orders),
                        "sentinel_ok": int(not self.config.killswitch_path.exists()),
                    }
                )

            # Auto-checkpoint state every 20s
            if tick_idx % 40 == 0:
                await self.save_cloud_checkpoint()

    def build_cockpit_snapshot(self) -> Dict[str, Any]:
        eq = self.current_equity_usd
        init_eq = self.config.risk.initial_equity_usd
        exp = self.risk.compute_portfolio_exposures(self.ems.positions, eq)
        dd_pct = max(0.0, (self.high_water_24h - eq) / max(self.high_water_24h, 1.0)) * 100.0

        sentinel_data: Dict[str, Any] = {
            "sentinel_pid_active": bool(self._sentinel_proc and self._sentinel_proc.poll() is None),
            "killswitch_active": self.config.killswitch_path.exists(),
            "dcp_window_sec": self.config.risk.dcp_deadman_timeout_sec,
        }
        sentinel_status_file = self.config.data_dir / "sentinel_status.json"
        if sentinel_status_file.exists():
            try:
                sentinel_data.update(json.loads(sentinel_status_file.read_text(encoding="utf-8")))
            except Exception:
                pass
        # Ground-truth lockfile overrides any stale cached status entry
        sentinel_data["killswitch_active"] = self.config.killswitch_path.exists()

        # Top-20 universe rows sorted by liquidity score
        universe_rows = []
        for sym in self.sensory.universe:
            s = self.ring.slots.get(sym)
            if not s:
                continue
            universe_rows.append(
                {
                    "symbol": s.symbol,
                    "price": round(s.mid_price, 6),
                    "microprice": round(s.microprice, 6),
                    "spread_bps": round(s.spread_bps, 4),
                    "mp_skew_bps": round(s.microprice_skew_bps, 2),
                    "ofi_z": round(s.ofi_z, 2),
                    "cvd_div": round(s.cvd_divergence, 2),
                    "oi_usd_m": round(s.open_interest_usd / 1e6, 2),
                    "oi_delta_pct": round(s.oi_delta_pct, 2),
                    "funding_apr_pct": round(s.funding_apr_pct, 2),
                    "basis_bps": round(s.basis_bps, 2),
                    "hurst": round(s.hurst_exponent, 3),
                    "btc_beta": round(s.btc_beta, 2),
                    "vol_24h_m": round(s.quote_volume_24h_usd / 1e6, 1),
                    "chg_24h_pct": round(s.price_change_24h_pct, 2),
                    "regime": s.regime,
                }
            )

        positions_list = [
            {
                "symbol": p.symbol,
                "side": p.side,
                "pod": p.pod,
                "venue": p.venue,
                "entry_price": round(p.entry_price, 6),
                "mark_price": round(p.mark_price, 6),
                "stop_price": round(p.stop_price, 6),
                "target_price": round(p.target_price, 6),
                "notional_usd": round(p.notional_usd, 2),
                "unrealized_pnl_usd": round(p.unrealized_pnl_usd, 2),
                "unrealized_pnl_bps": round(p.unrealized_pnl_bps, 2),
                "btc_beta": p.btc_beta,
                "shadow": p.shadow,
            }
            for p in self.ems.positions.values()
        ]

        resting_list = [
            {
                "client_order_id": o.client_order_id,
                "symbol": o.symbol,
                "venue": o.venue,
                "pod": o.pod,
                "side": o.side,
                "state": o.state,
                "limit_price": round(o.limit_price, 6),
                "notional_usd": round(o.notional_usd, 2),
                "queue_pct": round(100.0 * o.queue_ahead_qty / max(o.initial_top_qty, 1e-6), 1),
                "meta_prob": o.meta_prob,
                "repeg_count": o.repeg_count,
                "shadow": o.shadow,
            }
            for o in self.ems.active_orders.values()
        ]

        total_fills = self.ems.total_maker_fills + self.ems.total_taker_fills
        maker_ratio = (self.ems.total_maker_fills / total_fills * 100.0) if total_fills > 0 else 100.0

        return {
            "version": VERSION_TAG,
            "pin_required": bool(self.config.admin_pin),
            "cloud_redis_enabled": bool(self.config.upstash_redis_url and self.config.upstash_redis_token),
            "uptime_sec": round(time.time() - self.started_ts, 1),
            "mode": self.config.mode.value,
            "venue_status": self.sensory.venue_status,
            "live_ws_connected": self.sensory.live_stream_connected,
            "messages_per_sec": self.sensory.messages_per_sec,
            "events_ingested": self.ring.total_events_ingested,
            "ticks_conflated": self.ring.total_ticks_conflated,
            "portfolio": {
                "equity_usd": round(eq, 2),
                "initial_equity_usd": round(init_eq, 2),
                "net_pnl_usd": round(eq - init_eq, 2),
                "net_pnl_pct": round(((eq / max(init_eq, 1.0)) - 1.0) * 100.0, 3),
                "realized_pnl_usd": round(self.ems.realized_pnl_usd, 2),
                "unrealized_pnl_usd": exp["unrealized_pnl_usd"],
                "gross_notional_usd": exp["gross_notional_usd"],
                "gross_leverage": exp["gross_leverage"],
                "net_btc_beta_pct": round(exp["net_btc_beta_pct"] * 100.0, 2),
                "max_net_btc_beta_pct": round(self.config.risk.max_net_btc_beta_pct * 100.0, 1),
                "drawdown_24h_pct": round(dd_pct, 3),
                "max_daily_drawdown_pct": round(self.config.risk.max_daily_drawdown_pct * 100.0, 1),
                "equity_curve": list(self.equity_history)[-120:],
            },
            "execution_stats": {
                "maker_fills": self.ems.total_maker_fills,
                "taker_fills": self.ems.total_taker_fills,
                "maker_ratio_pct": round(maker_ratio, 1),
                "fees_paid_usd": round(self.ems.fees_paid_usd, 2),
                "maker_fee_saved_usd": round(self.ems.maker_fee_saved_usd, 2),
                "toxic_cancels_count": self.ems.toxic_cancels_count,
                "toxic_adverse_saved_usd": round(self.ems.toxic_adverse_saved_usd, 2),
            },
            "brain": {
                "global_regime": self.brain.global_regime,
                "regime_counts": self.brain.regime_counts,
                "onnx_backend": self.brain.meta_labeler.backend,
                "validation_auc": self.brain.meta_labeler.validation_auc,
                "avg_inference_us": self.brain.meta_labeler.avg_inference_us,
                "meta_prob_threshold": self.config.meta_prob_threshold,
                "pod_weights": self.config.pod_weights,
                "pod_shadow_mode": self.brain.pod_shadow_mode,
            },
            "risk_stats": {
                "approved": self.risk.total_approved,
                "vetoed": self.risk.total_vetoed,
                "shadow_routed": self.risk.total_shadow_routed,
                "veto_breakdown": self.risk.veto_breakdown,
            },
            "sentinel": sentinel_data,
            "markouts": self.telemetry.summary_curve(),
            "universe": universe_rows,
            "positions": positions_list,
            "resting_orders": resting_list,
            "recent_orders": list(self.ems.order_history)[:25],
            "closed_trades": list(self.ems.closed_trades)[:25],
            "signals": list(self.signal_feed)[:30],
            "journal_tail": list(self.journal.recent_events)[:35],
            "credentials_masked": self.config.credentials.masked_summary(),
        }


def create_web_app(engine: AegisQuantEngine) -> web.Application:
    @web.middleware
    async def cors_and_host_middleware(request: web.Request, handler):
        if request.method == "OPTIONS":
            resp = web.Response(status=204)
        else:
            resp = await handler(request)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Aegis-Pin"
        return resp

    def check_pin_or_reject(request: web.Request) -> Optional[web.Response]:
        pin = request.headers.get("X-Aegis-Pin", "")
        if not engine.verify_pin(pin):
            return web.json_response(
                {"ok": False, "error": "INVALID_OPERATOR_PIN", "message": "Valid Operator PIN required."},
                status=401,
            )
        return None

    app = web.Application(middlewares=[cors_and_host_middleware])

    async def index_handler(_request: web.Request) -> web.Response:
        html_file = UI_DIR / "index.html"
        return web.FileResponse(html_file)

    async def health_handler(_request: web.Request) -> web.Response:
        # Ultra-lightweight (<140 bytes) endpoint for Render Health Check + UptimeRobot 5-min ping
        return web.json_response(
            {
                "ok": True,
                "v": VERSION_TAG,
                "uptime": round(time.time() - engine.started_ts, 1),
                "ws": engine.sensory.live_stream_connected,
                "coins": len(engine.sensory.universe),
                "equity": round(engine.current_equity_usd, 2),
            }
        )

    async def auth_verify_handler(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        pin = str(body.get("pin", "") or request.headers.get("X-Aegis-Pin", ""))
        if not engine.verify_pin(pin):
            return web.json_response({"ok": False, "error": "INVALID_PIN"}, status=401)
        return web.json_response({"ok": True})

    async def state_handler(_request: web.Request) -> web.Response:
        return web.json_response(engine.build_cockpit_snapshot())

    async def backup_state_handler(_request: web.Request) -> web.Response:
        return web.json_response(engine.export_state_bundle())

    async def restore_state_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        body = await request.json()
        engine.restore_state_bundle(body)
        await engine.save_cloud_checkpoint()
        return web.json_response({"ok": True, "equity_usd": round(engine.current_equity_usd, 2)})

    async def symbol_detail_handler(request: web.Request) -> web.Response:
        sym = request.match_info.get("symbol", "BTCUSDT").upper()
        slot = engine.ring.slots.get(sym)
        if not slot:
            return web.json_response({"error": f"Unknown symbol {sym}"}, status=404)
        pos = engine.ems.positions.get(sym)
        orders = [
            {
                "client_order_id": o.client_order_id,
                "side": o.side,
                "limit_price": o.limit_price,
                "state": o.state,
            }
            for o in engine.ems.active_orders.values()
            if o.symbol == sym
        ]
        return web.json_response(
            {
                "symbol": sym,
                "mid_price": slot.mid_price,
                "microprice": slot.microprice,
                "spread_bps": round(slot.spread_bps, 4),
                "regime": slot.regime,
                "bids_l5": slot.bids_l5 or [[slot.spot_bid, slot.spot_bid_qty]],
                "asks_l5": slot.asks_l5 or [[slot.spot_ask, slot.spot_ask_qty]],
                "mid_history": list(slot.mid_history)[-120:],
                "dollar_bars": [
                    {
                        "ts": b.ts_ns // 1_000_000,
                        "o": b.open,
                        "h": b.high,
                        "l": b.low,
                        "c": b.close,
                        "dv": round(b.dollar_volume, 0),
                        "imb": round(b.imbalance_ratio, 3),
                    }
                    for b in list(slot.dollar_bars)[-70:]
                ],
                "position": {
                    "side": pos.side,
                    "entry_price": pos.entry_price,
                    "stop_price": pos.stop_price,
                    "target_price": pos.target_price,
                }
                if pos
                else None,
                "resting_orders": orders,
            }
        )

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0, compress=15)
        await ws.prepare(request)
        engine.ws_clients.add(ws)
        try:
            await ws.send_str(json.dumps({"type": "STATE_SNAPSHOT", "data": engine.build_cockpit_snapshot()}))
            async for _msg in ws:
                pass
        finally:
            engine.ws_clients.discard(ws)
        return ws

    async def flash_crash_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        body = await request.json() if request.can_read_body else {}
        sym = body.get("symbol", "SOLUSDT")
        res = engine.sensory.trigger_flash_crash_stress_test(sym)
        return web.json_response({"ok": True, **res})

    async def toggle_pod_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        body = await request.json()
        pod = body.get("pod", "")
        if pod in engine.brain.pod_shadow_mode:
            if "shadow" in body:
                engine.brain.pod_shadow_mode[pod] = bool(body["shadow"])
            else:
                engine.brain.pod_shadow_mode[pod] = not engine.brain.pod_shadow_mode[pod]
        if pod in engine.config.pod_weights and "weight" in body:
            engine.config.pod_weights[pod] = max(0.0, min(2.0, float(body["weight"])))
        engine.journal.append(
            "OPERATOR_POD_CONFIG_UPDATED",
            pod,
            {
                "shadow_mode": engine.brain.pod_shadow_mode.get(pod),
                "weight": engine.config.pod_weights.get(pod),
            },
        )
        return web.json_response(
            {
                "ok": True,
                "pod_shadow_mode": engine.brain.pod_shadow_mode,
                "pod_weights": engine.config.pod_weights,
            }
        )

    async def flatten_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        body = await request.json() if request.can_read_body else {}
        reason = body.get("reason", "OPERATOR_MANUAL_KILL_SWITCH")
        engine.config.killswitch_path.write_text(reason, encoding="utf-8")
        res = engine.ems.emergency_flatten_all(reason=reason)
        await engine.save_cloud_checkpoint()
        return web.json_response({"ok": True, "killswitch_active": True, **res})

    async def reset_killswitch_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        engine.config.killswitch_path.unlink(missing_ok=True)
        engine.high_water_24h = engine.current_equity_usd
        engine.journal.append("KILL_SWITCH_RESET_BY_OPERATOR", "SYSTEM", {"equity_anchor": engine.high_water_24h})
        return web.json_response({"ok": True, "killswitch_active": False})

    async def backtest_handler(request: web.Request) -> web.Response:
        if request.method == "GET" and engine.cached_backtest:
            return web.json_response(engine.cached_backtest)
        if request.method == "POST":
            denied = check_pin_or_reject(request)
            if denied:
                return denied
        body = await request.json() if (request.method == "POST" and request.can_read_body) else {}
        res = await engine.backtester.run_comparison(
            initial_capital=float(body.get("initial_capital", 10_000.0)),
            maker_fee_bps=float(body.get("maker_fee_bps", engine.config.ems.maker_fee_bps)),
            taker_fee_bps=float(body.get("taker_fee_bps", engine.config.ems.taker_fee_bps)),
            meta_threshold=float(body.get("meta_threshold", engine.config.meta_prob_threshold)),
            max_leverage=float(body.get("max_leverage", 2.0)),
            interval=str(body.get("interval", "15m")),
        )
        engine.cached_backtest = res
        return web.json_response(res)

    async def verify_journal_handler(_request: web.Request) -> web.Response:
        res = engine.backtester.verify_journal_replay(engine.journal.active_log_path)
        return web.json_response(res)

    async def save_keys_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        body = await request.json()
        mode_str = body.get("mode")
        if mode_str in ("PAPER_LIVE", "TESTNET", "MAINNET"):
            engine.config.mode = ExecutionMode(mode_str)
        for field_name in (
            "binance_api_key",
            "binance_api_secret",
            "bybit_api_key",
            "bybit_api_secret",
            "sentinel_binance_key",
            "sentinel_binance_secret",
            "sentinel_bybit_key",
            "sentinel_bybit_secret",
            "upstash_redis_url",
            "upstash_redis_token",
        ):
            val = body.get(field_name)
            if isinstance(val, str) and val.strip():
                if field_name.startswith("upstash_"):
                    setattr(engine.config, field_name, val.strip())
                else:
                    setattr(engine.config.credentials, field_name, val.strip())

        # Persist to local .env safely with chmod 600 permissions
        env_lines = [
            f"AEGIS_MODE={engine.config.mode.value}",
            f"BINANCE_API_KEY={engine.config.credentials.binance_api_key}",
            f"BINANCE_API_SECRET={engine.config.credentials.binance_api_secret}",
            f"BYBIT_API_KEY={engine.config.credentials.bybit_api_key}",
            f"BYBIT_API_SECRET={engine.config.credentials.bybit_api_secret}",
            f"SENTINEL_BINANCE_KEY={engine.config.credentials.sentinel_binance_key}",
            f"SENTINEL_BINANCE_SECRET={engine.config.credentials.sentinel_binance_secret}",
            f"SENTINEL_BYBIT_KEY={engine.config.credentials.sentinel_bybit_key}",
            f"SENTINEL_BYBIT_SECRET={engine.config.credentials.sentinel_bybit_secret}",
            f"UPSTASH_REDIS_REST_URL={engine.config.upstash_redis_url}",
            f"UPSTASH_REDIS_REST_TOKEN={engine.config.upstash_redis_token}",
        ]
        env_file = BASE_DIR / ".env"
        env_file.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
        try:
            env_file.chmod(0o600)
        except Exception:
            pass
        await engine.save_cloud_checkpoint()
        return web.json_response(
            {
                "ok": True,
                "mode": engine.config.mode.value,
                "credentials_masked": engine.config.credentials.masked_summary(),
            }
        )

    async def set_capital_handler(request: web.Request) -> web.Response:
        denied = check_pin_or_reject(request)
        if denied:
            return denied
        body = await request.json() if request.can_read_body else {}
        cap = max(60.0, min(1_000_000.0, float(body.get("initial_equity_usd", 150.0))))
        # Cleanly close existing virtual positions, reset ledger cleanly to the new starting balance, and checkpoint
        engine.ems.emergency_flatten_all(reason=f"CAPITAL_PRESET_SWITCH_{int(cap)}")
        engine.ems.realized_pnl_usd = 0.0
        engine.ems.fees_paid_usd = 0.0
        engine.ems.maker_fee_saved_usd = 0.0
        engine.ems.total_maker_fills = 0
        engine.ems.total_taker_fills = 0
        engine.ems.toxic_cancels_count = 0
        engine.ems.toxic_adverse_saved_usd = 0.0
        engine.ems.closed_trades.clear()
        engine.config.risk.initial_equity_usd = cap
        engine.high_water_24h = cap
        engine.equity_history.clear()
        engine.config.killswitch_path.unlink(missing_ok=True)
        await engine.save_cloud_checkpoint()
        return web.json_response({"ok": True, "initial_equity_usd": cap, "micro_mode": cap < 400.0})

    app.router.add_get("/", index_handler)
    app.router.add_get("/api/health", health_handler)
    app.router.add_post("/api/auth/verify", auth_verify_handler)
    app.router.add_post("/api/config/capital", set_capital_handler)
    app.router.add_get("/api/state", state_handler)
    app.router.add_get("/api/state/backup", backup_state_handler)
    app.router.add_post("/api/state/restore", restore_state_handler)
    app.router.add_get("/api/symbol/{symbol}", symbol_detail_handler)
    app.router.add_get("/ws", ws_handler)
    app.router.add_post("/api/stress/flash-crash", flash_crash_handler)
    app.router.add_post("/api/pods/toggle-shadow", toggle_pod_handler)
    app.router.add_post("/api/sentinel/flatten", flatten_handler)
    app.router.add_post("/api/sentinel/reset", reset_killswitch_handler)
    app.router.add_get("/api/backtest/run", backtest_handler)
    app.router.add_post("/api/backtest/run", backtest_handler)
    app.router.add_get("/api/journal/verify", verify_journal_handler)
    app.router.add_post("/api/config/keys", save_keys_handler)

    async def on_startup(_app: web.Application) -> None:
        # Non-blocking background start so HTTP port opens in <0.2s for Cloud Health Checks!
        engine._boot_task = asyncio.create_task(engine.start_background_services())

    async def on_cleanup(_app: web.Application) -> None:
        await engine.shutdown()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app
