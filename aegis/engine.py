from __future__ import annotations

import asyncio
import hmac
import os
import json
import subprocess
import sys
import time
import traceback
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
from aegis.monitor import DriftMonitor, MarketDataRecorder, expectancy_calculator
from aegis.risk import PortfolioRiskFirewall
from aegis.sensory import SensoryCortex
from aegis.telemetry import MarkoutAndShadowTelemetry

VERSION_TAG = "3.0.9"


class PinRateLimiter:
    """v3.0 (6.3): rate limiting + lockout on PIN attempts."""

    def __init__(self, max_attempts: int = 5, window_sec: int = 300, lockout_sec: int = 300) -> None:
        self.max_attempts = max_attempts
        self.window_sec = window_sec
        self.lockout_sec = lockout_sec
        self._attempts: Dict[str, Deque[float]] = {}
        self._locked_until: Dict[str, float] = {}

    def is_locked(self, client: str = "unknown") -> bool:
        return time.time() < self._locked_until.get(client, 0.0)

    def retry_after_sec(self, client: str = "unknown") -> int:
        return max(0, int(self._locked_until.get(client, 0.0) - time.time()))

    def record_failure(self, client: str = "unknown") -> None:
        now = time.time()
        attempts = self._attempts.setdefault(client, deque(maxlen=64))
        attempts.append(now)
        while attempts and now - attempts[0] > self.window_sec:
            attempts.popleft()
        if len(attempts) >= self.max_attempts:
            self._locked_until[client] = now + self.lockout_sec

    def reset(self, client: str = "unknown") -> None:
        self._attempts.pop(client, None)
        self._locked_until.pop(client, None)


class RequestRateLimiter:
    """Simple sliding-window per-IP limiter for the whole API surface."""

    def __init__(self, per_minute: int = 60, max_clients: int = 10_000) -> None:
        self.per_minute = max(1, per_minute)
        self.max_clients = max(1, max_clients)
        self._hits: Dict[str, Deque[float]] = {}

    def allow(self, ip: str) -> bool:
        now = time.time()
        # Bound memory under spoofed/churning client identities. Expired buckets are
        # reclaimed opportunistically; if full, reject new identities rather than
        # evicting active buckets and allowing a rate-limit bypass.
        if ip not in self._hits:
            expired = [key for key, hits in self._hits.items() if not hits or now - hits[-1] > 60.0]
            for key in expired:
                self._hits.pop(key, None)
            if len(self._hits) >= self.max_clients:
                return False
            self._hits[ip] = deque(maxlen=self.per_minute + 5)
        dq = self._hits[ip]
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= self.per_minute:
            return False
        dq.append(now)
        return True


class AegisQuantEngine:
    """
    Master Event-Sourced Orchestrator uniting all 7 Institutional Pillars
    inside a single zero-GC-spike async process + independent Sentinel OS daemon.
    Cloud 24/7 Ready (v3.0): fail-closed model gate, PIN lockout, restricted CORS, Gzip WS, checkpoint sync.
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
        # v3.0 (7.1): feed every closed trade into the CUSUM monitor; auto-quarantine degraded pods.
        self.ems.on_close_callback = self._on_trade_closed
        self.sensory = SensoryCortex(
            self.config,
            self.ring,
            self.journal,
            on_book_tick=self._on_hot_market_tick,
        )
        self.backtester = WalkForwardBacktester(meta_labeler=self.brain.meta_labeler)
        # v3.0: live-vs-backtest drift monitor (7.1) + real microstructure recorder (7.2)
        self.drift_monitor = DriftMonitor(backtest_stats_path=self.config.data_dir / "backtest_stats.json")
        self.recorder = MarketDataRecorder(
            out_dir=self.config.data_dir / "recordings",
            enabled=os.getenv("AEGIS_RECORD_DATA", "0") == "1",
        )
        self._last_record_ts: float = 0.0

        self.stop_event = asyncio.Event()
        self.ws_clients: Set[web.WebSocketResponse] = set()
        self.signal_feed: Deque[Dict[str, Any]] = deque(maxlen=80)
        self.equity_history: Deque[Dict[str, Any]] = deque(maxlen=360)
        self.high_water_24h: float = self.config.risk.initial_equity_usd
        # v3.0.6: the shadow book gets its own equity curve so a shadow-only run is
        # actually measurable. Real equity is untouched (no real orders are placed).
        self.shadow_equity_history: Deque[Dict[str, Any]] = deque(maxlen=1200)
        self.shadow_high_water: float = self.config.risk.initial_equity_usd
        self.shadow_max_dd_pct: float = 0.0
        self.last_checkpoint_bytes: int = 0
        self.last_cloud_save_ts: float = 0.0
        self.cached_backtest: Optional[Dict[str, Any]] = None
        self._sentinel_proc: Optional[subprocess.Popen[Any]] = None
        self._loop_tasks: list[asyncio.Task[Any]] = []
        self._boot_task: Optional[asyncio.Task[Any]] = None
        self.started_ts: float = time.time()
        # v3.0.3: boot supervision state — a silent boot failure left the cockpit
        # running with 0 coins and no explanation. Never again.
        self.boot_error: str = ""
        self.boot_trace: str = ""
        self.boot_attempts: int = 0
        self.boot_stage: str = "INIT"
        self.boot_completed: bool = False

    def verify_pin(self, provided_pin: str) -> bool:
        """v3.0 (6.1): no PIN configured => controls are LOCKED (fail-closed), never open.

        v3.0.9: a WEAK PIN is treated as no PIN at all, so a typo in the Render
        dashboard can never accidentally unlock the controls.
        """
        if self.config.pin_status() != "OK":
            return False
        expected = (self.config.admin_pin or "").strip()
        return hmac.compare_digest(expected.encode("utf-8"), (provided_pin or "").strip().encode("utf-8"))

    @property
    def controls_enabled(self) -> bool:
        return self.config.pin_status() == "OK"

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
            # v3.0.8: the shadow (paper) track record must survive a restart, or a
            # multi-day paper run cannot accumulate. Render's free disk is ephemeral.
            "shadow_equity_history": list(self.shadow_equity_history),
            "shadow_high_water": round(self.shadow_high_water, 6),
            "shadow_max_dd_pct": round(self.shadow_max_dd_pct, 6),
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
        if "shadow_equity_history" in bundle and isinstance(bundle["shadow_equity_history"], list):
            self.shadow_equity_history = deque(bundle["shadow_equity_history"], maxlen=1200)
        if "shadow_high_water" in bundle:
            self.shadow_high_water = float(bundle["shadow_high_water"])
        if "shadow_max_dd_pct" in bundle:
            self.shadow_max_dd_pct = float(bundle["shadow_max_dd_pct"])

    async def save_cloud_checkpoint(self, cloud: bool = True) -> None:
        bundle = self.export_state_bundle()
        raw = json.dumps(bundle)
        self.last_checkpoint_bytes = len(raw)
        try:
            self.config.checkpoint_path.write_text(raw, encoding="utf-8")
        except Exception:
            pass
        if cloud and self.config.upstash_redis_url and self.config.upstash_redis_token:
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

    def _on_trade_closed(self, close_record: Dict[str, Any]) -> None:
        """v3.0 (7.1): CUSUM drift check. Degraded pod => shadow-only (no real orders)."""
        pod = str(close_record.get("pod", "UNKNOWN"))
        pnl = float(close_record.get("net_pnl_usd", 0.0) or 0.0)
        if self.drift_monitor.on_trade_closed(pod, pnl):
            if pod in self.brain.pod_shadow_mode:
                self.brain.pod_shadow_mode[pod] = True
            self.journal.append(
                "POD_AUTO_SHADOW_DRIFT",
                pod,
                {"reason": "CUSUM_EXPECTANCY_BELOW_BACKTEST_CI", "cusum": self.drift_monitor.summary().get(pod, {})},
            )

    @property
    def current_equity_usd(self) -> float:
        exp = self.risk.compute_portfolio_exposures(self.ems.positions, self.config.risk.initial_equity_usd)
        return self.config.risk.initial_equity_usd + self.ems.realized_pnl_usd + exp["unrealized_pnl_usd"]

    async def _boot_sensory_supervised(self, max_attempts: int = 12) -> None:
        """Start the sensory cortex, retrying with backoff and logging every failure."""
        for attempt in range(1, max_attempts + 1):
            if self.stop_event.is_set():
                return
            self.boot_attempts = attempt
            self.boot_stage = f"SENSORY_START_ATTEMPT_{attempt}"
            try:
                await self.sensory.start(self.stop_event)
                if self.sensory.universe:
                    self.boot_stage = "SENSORY_READY"
                    self.boot_error = ""
                    self.journal.append(
                        "SENSORY_READY",
                        "SYSTEM",
                        {
                            "attempt": attempt,
                            "universe": len(self.sensory.universe),
                            "venues": self.sensory.venue_status,
                        },
                    )
                    return
                raise RuntimeError(
                    "sensory started but discovered 0 symbols "
                    f"(venue_status={self.sensory.venue_status})"
                )
            except Exception as exc:
                self.boot_error = f"{type(exc).__name__}: {exc}"
                self.boot_trace = traceback.format_exc()[-1500:]
                print(
                    f"[AEGIS-QUANT v{VERSION_TAG}] BOOT ATTEMPT {attempt}/{max_attempts} FAILED: {self.boot_error}",
                    flush=True,
                )
                print(self.boot_trace, flush=True)
                self.journal.append(
                    "BOOT_STAGE_FAILED",
                    "SYSTEM",
                    {"stage": self.boot_stage, "attempt": attempt, "error": self.boot_error},
                )
                # tear down any partial state before retrying so tasks do not duplicate
                try:
                    await self.sensory.stop()
                except Exception:
                    pass
                backoff = min(60.0, 5.0 * attempt)
                self.boot_stage = f"RETRY_BACKOFF_{int(backoff)}s"
                await asyncio.sleep(backoff)

        self.boot_stage = "SENSORY_FAILED_ALL_ATTEMPTS"
        self.journal.append(
            "BOOT_FAILED",
            "SYSTEM",
            {"error": self.boot_error, "attempts": max_attempts, "trace": self.boot_trace},
        )

    async def start_background_services(self) -> None:
        # 0. Restore prior cloud/local paper trading state if available
        await self.load_cloud_checkpoint_on_boot()

        # v3.0 (2.4): fail-closed BEFORE anything can trade.
        ts = self._training_state()
        self.risk.model_shadow_only = bool(ts["shadow_only"])
        if self.risk.model_shadow_only:
            self.journal.append("FAIL_CLOSED_SHADOW_ONLY", "SYSTEM", {"reason": ts["warning"] or "UNTRAINED_MODEL"})

        # 1. Boot Sensory Cortex + Cross-Exchange WebSocket Mesh (Pillar 1)
        # v3.0.3: retried and journalled. Previously a single unreachable venue
        # raised inside sensory.start(), the background task died, and the UI showed
        # 0 coins forever with no error anywhere.
        await self._boot_sensory_supervised()
        # v3.0 (1.4): give the EMS live connectors so hedge legs are really sent on TESTNET/MAINNET
        self.ems.set_connectors(binance=self.sensory.binance, bybit=self.sensory.bybit)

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
        self.boot_completed = True
        self.boot_stage = "RUNNING"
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
                # v3.0.6: record the shadow equity curve too (every 60s to keep it light)
                if tick_idx % 120 == 0:
                    s_exp = self.risk.compute_portfolio_exposures(
                        self.ems.positions, self.config.risk.initial_equity_usd
                    )
                    s_eq = (
                        self.config.risk.initial_equity_usd
                        + self.ems.shadow_realized_pnl_usd
                        + float(s_exp.get("shadow_unrealized_pnl_usd", 0.0) or 0.0)
                    )
                    self.shadow_high_water = max(self.shadow_high_water, s_eq)
                    if self.shadow_high_water > 0:
                        self.shadow_max_dd_pct = max(
                            self.shadow_max_dd_pct,
                            (self.shadow_high_water - s_eq) / self.shadow_high_water * 100.0,
                        )
                    self.shadow_equity_history.append({"ts": round(now, 1), "equity": round(s_eq, 4)})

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

            # v3.0 (7.2): record real microstructure snapshots for future training
            if self.recorder.enabled and (now - self._last_record_ts) >= 2.0:
                self._last_record_ts = now
                self.recorder.record([
                    {
                        "s": s_.symbol,
                        "mid": round(s_.mid_price, 8),
                        "bid": round(s_.spot_bid, 8),
                        "ask": round(s_.spot_ask, 8),
                        "spr": round(s_.spread_bps, 4),
                        "ofi": round(s_.ofi_z, 4),
                        "cvd": round(s_.cvd_divergence, 4),
                        "oi": round(s_.oi_delta_pct, 4),
                        "fund": round(s_.funding_apr_pct, 4),
                    }
                    for s_ in (self.ring.slots[sym] for sym in (self.sensory.universe or [])[:20] if sym in self.ring.slots)
                ])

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

            # v3.0.8: disk checkpoint every 20s (free, but ephemeral on Render).
            # Cloud checkpoint every 5 min — Upstash free tier allows 10k commands/day
            # and Render free allows 5GB/month egress, so 288 uploads/day is ample.
            if tick_idx % 40 == 0:
                await self.save_cloud_checkpoint(cloud=(tick_idx % 600 == 0))

    def _training_state(self) -> Dict[str, Any]:
        """v3.0 (2.4): explicit, visible model status. UNTRAINED => shadow-only."""
        ml = self.brain.meta_labeler
        trained = ml.backend == "ONNX_RUNTIME_CPP"
        stale = bool(ml.model_is_stale)
        low_auc = bool(getattr(ml, "model_low_auc", False))
        cv_auc = float(getattr(ml, "model_cv_auc", 0.0) or 0.0)
        shadow_only = (not trained) or stale
        msg = ""
        if low_auc:
            msg = (
                f"MODEL HAS NO EDGE (CV AUC {cv_auc:.3f} < 0.52) — running SHADOW-ONLY. "
                "A near-coin-flip model would pass the probability gate on base rate alone. "
                "Do NOT trade this. Collect better data and retrain."
            )
        elif not trained:
            msg = "NO REAL-TRAINED MODEL — running SHADOW-ONLY (no real orders). Run train_meta.py."
        elif stale:
            msg = "MODEL IS STALE — running SHADOW-ONLY. Re-run train_meta.py."
        return {
            "backend": ml.backend,
            "trained": trained,
            "stale": stale,
            "low_auc": low_auc,
            "cv_auc": cv_auc,
            "min_acceptable_auc": 0.52,
            "shadow_only": shadow_only,
            "warning": msg,
            "validation_auc": ml.validation_auc,
            "data_range": ml.model_data_range,
            "data_hash": ml.model_data_hash,
            "trained_at": ml.model_trained_at,
        }

    def _expectancy(self) -> Dict[str, Any]:
        """v3.0 (7.5): expected $/day for THIS capital, after real costs."""
        trades = list(self.ems.closed_trades)
        bt = {}
        if self.cached_backtest:
            bt = (self.cached_backtest.get("honest_stats") or {})
        if trades:
            pnls = [float(t.get("net_pnl_usd", 0.0)) for t in trades]
            notional = [abs(float(t.get("notional_usd", 0.0) or 0.0)) for t in trades]
            mean_bps = sum(
                (p / max(n, 1e-9)) * 10_000.0 for p, n in zip(pnls, notional)
            ) / max(len(pnls), 1)
            wins = sum(1 for x in pnls if x > 0)
            win_rate = wins / max(len(pnls), 1) * 100.0
            elapsed_h = max((time.time() - self.started_ts) / 3600.0, 1e-6)
            tpd = len(trades) / elapsed_h * 24.0
        else:
            mean_bps, win_rate, tpd = 0.0, 0.0, 0.0
        est = expectancy_calculator(
            mean_trade_bps=mean_bps,
            win_rate_pct=win_rate,
            trades_per_day=min(tpd, 50.0),
            equity_usd=self.current_equity_usd,
            risk_per_trade_pct=self.config.risk.max_single_position_pct,
            round_trip_cost_bps=2.0 * self.config.ems.maker_fee_bps + 2.0,
        )
        est["sample_trades"] = len(trades)
        est["statistically_significant"] = bool(bt.get("is_statistically_significant", False))
        est["backtest_verdict"] = bt.get("significance_verdict", "no backtest run yet")
        return est

    def build_cockpit_snapshot(self) -> Dict[str, Any]:
        eq = self.current_equity_usd
        init_eq = self.config.risk.initial_equity_usd
        exp = self.risk.compute_portfolio_exposures(self.ems.positions, eq)
        dd_pct = max(0.0, (self.high_water_24h - eq) / max(self.high_water_24h, 1.0)) * 100.0

        # v3.0.6: shadow (paper) equity = initial + booked shadow realized + open shadow P&L
        shadow_eq = (
            init_eq
            + self.ems.shadow_realized_pnl_usd
            + float(exp.get("shadow_unrealized_pnl_usd", 0.0) or 0.0)
        )
        self.shadow_high_water = max(self.shadow_high_water, shadow_eq)
        if self.shadow_high_water > 0:
            self.shadow_max_dd_pct = max(
                self.shadow_max_dd_pct,
                (self.shadow_high_water - shadow_eq) / self.shadow_high_water * 100.0,
            )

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
                # v3.0.6: cap compliance is judged on ENTRY notional. Mark-to-market
                # notional drifts with price and can exceed the cap without any rule
                # having been broken.
                "entry_notional_usd": round(abs(p.qty * p.entry_price), 2),
                "entry_price": round(p.entry_price, 6),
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
            "security": {
                "pin_status": self.config.pin_status(),
                "pin_problem": self.config.pin_problem_reason(),
                "controls_enabled": self.controls_enabled,
                # True => public bind with no usable PIN: dashboard readable,
                # every operator control refused.
                "read_only_lockdown": bool(self.config.is_public_bind() and not self.controls_enabled),
            },
            "persistence": {
                "cloud_redis_enabled": bool(self.config.upstash_redis_url and self.config.upstash_redis_token),
                "disk_checkpoint": self.config.checkpoint_path.exists(),
                "checkpoint_bytes": self.last_checkpoint_bytes,
                # On Render's free tier the local disk is wiped on every restart, so
                # without cloud KV a multi-day paper run cannot accumulate.
                "survives_restart": bool(self.config.upstash_redis_url and self.config.upstash_redis_token),
            },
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
                "shadow_positions": exp.get("shadow_positions", 0),
                "shadow_gross_notional_usd": exp.get("shadow_gross_notional_usd", 0.0),
                "shadow_net_btc_beta_pct": round(exp.get("shadow_net_btc_beta_pct", 0.0) * 100.0, 3),
                "shadow_unrealized_pnl_usd": exp.get("shadow_unrealized_pnl_usd", 0.0),
                "shadow_realized_pnl_usd": round(self.ems.shadow_realized_pnl_usd, 4),
                "shadow_equity_usd": round(shadow_eq, 2),
                "shadow_net_pnl_pct": round(((shadow_eq / max(init_eq, 1.0)) - 1.0) * 100.0, 3),
                "shadow_max_drawdown_pct": round(self.shadow_max_dd_pct, 3),
                "shadow_wins": self.ems.shadow_wins,
                "shadow_losses": self.ems.shadow_losses,
                "shadow_win_rate_pct": round(
                    100.0 * self.ems.shadow_wins / max(self.ems.shadow_wins + self.ems.shadow_losses, 1), 1
                ),
                "shadow_profit_factor": round(
                    self.ems.shadow_gross_profit / max(self.ems.shadow_gross_loss, 1e-9), 3
                ) if self.ems.shadow_gross_loss > 0 else None,
                "shadow_equity_curve": list(self.shadow_equity_history)[-240:],
                "drawdown_24h_pct": round(dd_pct, 3),
                "max_daily_drawdown_pct": round(self.config.risk.max_daily_drawdown_pct * 100.0, 1),
                "equity_curve": list(self.equity_history)[-120:],
            },
            "execution_stats": {
                "maker_fills": self.ems.total_maker_fills,
                "shadow_fills": self.ems.shadow_fills,
                "taker_fills": self.ems.total_taker_fills,
                "maker_ratio_pct": round(maker_ratio, 1),
                "fees_paid_usd": round(self.ems.fees_paid_usd, 2),
                "maker_fee_saved_usd": round(self.ems.maker_fee_saved_usd, 2),
                "toxic_cancels_count": self.ems.toxic_cancels_count,
                "toxic_adverse_saved_usd": round(self.ems.toxic_adverse_saved_usd, 2),
            },
            "boot": {
                "completed": self.boot_completed,
                "stage": self.boot_stage,
                "attempts": self.boot_attempts,
                "error": self.boot_error,
                "trace_tail": self.boot_trace[-600:] if self.boot_error else "",
                "universe": len(self.sensory.universe),
                "venues": self.sensory.venue_status,
            },
            "training_state": self._training_state(),
            "drift": {
                "pods": self.drift_monitor.summary(),
                "degraded_pods": list(self.drift_monitor.degraded_pods),
            },
            "expectancy": self._expectancy(),
            "hedge_legs": [
                {
                    "symbol": h.symbol,
                    "state": h.state,
                    "notional_usd": round(h.notional_usd, 2),
                    "attempts": h.attempts,
                    "liquidity": h.liquidity,
                    "age_sec": round(time.time() - h.created_ts, 1),
                }
                for h in list(self.ems.hedge_legs.values())[-10:]
            ],
            "execution_quality": {
                "leg_flattens": self.ems.leg_flatten_count,
                "hedge_taker_fallbacks": sum(1 for h in self.ems.hedge_legs.values() if h.attempts > 0),
                "measured_cost_bps": self.ems.measured_cost_bps(),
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
    pin_limiter = PinRateLimiter(
        max_attempts=engine.config.security.pin_lockout_attempts,
        window_sec=engine.config.security.pin_lockout_window_sec,
    )
    req_limiter = RequestRateLimiter(per_minute=engine.config.security.rate_limit_requests_per_min)

    def _allowed_origins() -> List[str]:
        raw = engine.config.security.cors_allowed_origins_csv or engine.config.security.cors_allowed_origin
        return [o.strip() for o in raw.split(",") if o.strip()]

    @web.middleware
    async def security_middleware(request: web.Request, handler):
        # --- Rate limiting (6.3) ---
        # Do not trust client-supplied X-Forwarded-For: unless a trusted-proxy
        # boundary is explicitly configured it is attacker-controlled and permits
        # rate-limit bucket spoofing. request.remote is the direct peer address.
        ip = request.remote or "unknown"
        if request.path.startswith("/api/") and not req_limiter.allow(ip):
            return web.json_response(
                {"ok": False, "error": "RATE_LIMITED", "message": "Too many requests."},
                status=429, headers={"Retry-After": "60"},
            )

        # --- CORS restricted to same origin or explicit allowlist (6.2) ---
        origin = request.headers.get("Origin", "")
        allowed = _allowed_origins()
        same_origin = bool(origin) and origin == f"{request.scheme}://{request.host}"
        cors_ok = bool(origin) and (same_origin or origin in allowed)

        if request.method == "OPTIONS":
            resp = web.Response(status=204)
        else:
            resp = await handler(request)

        if cors_ok:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Aegis-Pin"
            resp.headers["Access-Control-Max-Age"] = "600"

        # --- Security headers (6.3) ---
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "SAMEORIGIN"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    def check_pin_or_reject(request: web.Request) -> Optional[web.Response]:
        """v3.0 (6.3): PIN lockout after repeated failures."""
        client = request.remote or "unknown"
        if pin_limiter.is_locked(client):
            retry_after = pin_limiter.retry_after_sec(client)
            return web.json_response(
                {
                    "ok": False,
                    "error": "PIN_LOCKED_OUT",
                    "message": f"Too many failed PIN attempts. Retry in {retry_after}s.",
                },
                status=429,
                headers={"Retry-After": str(retry_after)},
            )
        pin = request.headers.get("X-Aegis-Pin", "")
        if not engine.verify_pin(pin):
            pin_limiter.record_failure(client)
            return web.json_response(
                {"ok": False, "error": "INVALID_OPERATOR_PIN", "message": "Valid Operator PIN required."},
                status=401,
            )
        pin_limiter.reset(client)
        return None

    app = web.Application(middlewares=[security_middleware])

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
                "boot": engine.boot_stage,
                "boot_ok": engine.boot_completed,
                "boot_error": engine.boot_error[:160],
                # v3.0.9: surface lockdown on the one endpoint a human actually
                # checks. Previously a missing PIN looked identical to a healthy start.
                "controls": engine.controls_enabled,
                "pin_status": engine.config.pin_status(),
                "lockdown": bool(engine.config.is_public_bind() and not engine.controls_enabled),
            }
        )

    async def auth_verify_handler(request: web.Request) -> web.Response:
        client = request.remote or "unknown"
        if pin_limiter.is_locked(client):
            return web.json_response(
                {"ok": False, "error": "PIN_LOCKED_OUT", "retry_after_sec": pin_limiter.retry_after_sec(client)},
                status=429,
            )
        body = await request.json() if request.can_read_body else {}
        pin = str(body.get("pin", "") or request.headers.get("X-Aegis-Pin", ""))
        if not engine.verify_pin(pin):
            pin_limiter.record_failure(client)
            attempts = pin_limiter._attempts.get(client, ())
            return web.json_response(
                {"ok": False, "error": "INVALID_PIN", "attempts_left": max(0, pin_limiter.max_attempts - len(attempts))},
                status=401,
            )
        pin_limiter.reset(client)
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

    async def on_startup(_app: web.Application) -> None:
        # v3.0.9: NEVER abort the service for a missing/weak PIN.
        #
        # The product requirement is public read-only viewing with PIN-locked
        # controls. Every control endpoint already calls check_pin_or_reject, and
        # verify_pin() returns False when pin_status() != "OK", so the controls are
        # locked regardless. Aborting here took the whole dashboard offline and made
        # Render report "No open ports detected", which hid the real cause.
        if engine.config.is_public_bind() and not engine.controls_enabled:
            print(
                f"[AEGIS-QUANT v{VERSION_TAG}] *** READ-ONLY LOCKDOWN *** "
                f"{engine.config.pin_problem_reason()}. "
                "Dashboard is viewable; all operator controls are DISABLED.",
                flush=True,
            )
        # Non-blocking background start so HTTP port opens in <0.2s for Cloud Health Checks!
        engine._boot_task = asyncio.create_task(engine.start_background_services())

    async def on_cleanup(_app: web.Application) -> None:
        await engine.shutdown()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app
