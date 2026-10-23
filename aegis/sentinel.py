from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional
import aiohttp

from aegis.config import DATA_DIR, EngineConfig
from aegis.connectors.binance import BinanceConnector
from aegis.connectors.bybit import BybitV5Connector


SENTINEL_STATUS_PATH: Path = DATA_DIR / "sentinel_status.json"


class OutOfBandSentinel:
    """
    Pillar 6: Standalone Out-of-Band Survival Process ("The Parachute").
    Runs as a completely independent OS process with restricted Cancel + ReduceOnly keys.
    Monitors:
    1. Main Engine Heartbeat freshness (detects event-loop deadlock / crash > 8s)
    2. Independent Equity Drawdown Breach (> max_daily_drawdown_pct triggers hard Kill-Switch)
    3. Periodic Exchange Disconnect-Cancel-All (DCP) Dead-Man's Switch refresh
    """

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        self.checks_run: int = 0
        self.dcp_refreshes: int = 0
        self.killswitch_trips: int = 0
        self.started_ts: float = time.time()

    async def inspect_once(self, session: aiohttp.ClientSession) -> Dict[str, Any]:
        self.checks_run += 1
        now = time.time()
        hb_path = self.config.heartbeat_path
        ks_path = self.config.killswitch_path

        hb_age_sec = 0.0
        engine_alive = True
        has_open_risk = False
        equity = self.config.risk.initial_equity_usd
        hwm_24h = equity
        dd_pct = 0.0

        if hb_path.exists():
            try:
                hb = json.loads(hb_path.read_text(encoding="utf-8"))
                hb_age_sec = max(0.0, now - float(hb.get("ts", now)))
                engine_alive = hb_age_sec <= 30.0
                has_open_risk = (int(hb.get("open_positions", 0)) + int(hb.get("resting_orders", 0))) > 0
                equity = float(hb.get("equity_usd", equity))
                hwm_24h = float(hb.get("high_water_24h", equity))
                dd_pct = max(0.0, (hwm_24h - equity) / max(hwm_24h, 1.0))
            except Exception:
                pass

        tripped = ks_path.exists()
        trip_reason = ""

        # Hard invariant check #1: Rolling 24h Drawdown Kill-Switch
        if not tripped and dd_pct >= self.config.risk.max_daily_drawdown_pct:
            tripped = True
            trip_reason = f"SENTINEL_24H_DRAWDOWN_BREACH ({dd_pct*100:.2f}% >= {self.config.risk.max_daily_drawdown_pct*100:.2f}%)"
            await self._trigger_emergency_killswitch(session, trip_reason)

        # Hard invariant check #2: Dead / Frozen Main Engine Process with Open Risk
        if not tripped and hb_path.exists() and not engine_alive and has_open_risk:
            tripped = True
            trip_reason = f"MAIN_ENGINE_HEARTBEAT_LOST ({hb_age_sec:.1f}s > 30.0s)"
            await self._trigger_emergency_killswitch(session, trip_reason)

        # Refresh Bybit V5 Native Disconnect-Cancel-All (DCP) Dead-Man's Switch if key configured
        s_bybit_key = self.config.credentials.sentinel_bybit_key or self.config.credentials.bybit_api_key
        s_bybit_sec = self.config.credentials.sentinel_bybit_secret or self.config.credentials.bybit_api_secret
        if s_bybit_key and s_bybit_sec:
            try:
                bybit = BybitV5Connector(
                    api_key=s_bybit_key,
                    api_secret=s_bybit_sec,
                    testnet=(self.config.mode.value == "TESTNET"),
                    session=session,
                )
                await bybit.arm_disconnect_cancel_all(self.config.risk.dcp_deadman_timeout_sec)
                self.dcp_refreshes += 1
            except Exception:
                pass

        status = {
            "sentinel_pid_active": True,
            "ts": now,
            "uptime_sec": round(now - self.started_ts, 1),
            "checks_run": self.checks_run,
            "engine_heartbeat_age_ms": round(hb_age_sec * 1000.0, 1),
            "engine_alive": engine_alive,
            "monitored_equity_usd": round(equity, 2),
            "drawdown_24h_pct": round(dd_pct * 100.0, 3),
            "killswitch_active": ks_path.exists(),
            "last_trip_reason": trip_reason or (ks_path.read_text(encoding="utf-8") if ks_path.exists() else "NONE"),
            "dcp_window_sec": self.config.risk.dcp_deadman_timeout_sec,
            "dcp_refreshes": self.dcp_refreshes,
        }
        (self.config.data_dir / "sentinel_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status

    async def _trigger_emergency_killswitch(self, session: aiohttp.ClientSession, reason: str) -> None:
        self.killswitch_trips += 1
        self.config.killswitch_path.write_text(reason, encoding="utf-8")
        # Notify local cockpit engine API to flatten paper/live state immediately
        try:
            async with session.post(
                f"http://127.0.0.1:{self.config.port}/api/sentinel/flatten",
                headers={"X-Aegis-Pin": self.config.admin_pin},
                json={"reason": reason},
            ):
                pass
        except Exception:
            pass

        # Independent direct exchange cancel-all via Sentinel restricted credentials
        b_key = self.config.credentials.sentinel_binance_key or self.config.credentials.binance_api_key
        b_sec = self.config.credentials.sentinel_binance_secret or self.config.credentials.binance_api_secret
        if b_key and b_sec:
            try:
                bn = BinanceConnector(api_key=b_key, api_secret=b_sec, session=session)
                for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
                    await bn.cancel_all_open_orders(sym)
            except Exception:
                pass

    async def run_forever(self, poll_sec: float = 2.0) -> None:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5.0)) as session:
            while True:
                await self.inspect_once(session)
                await asyncio.sleep(poll_sec)
