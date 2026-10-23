#!/usr/bin/env python3
"""
AEGIS-QUANT v2.0 — Live Trading & Telemetry Cockpit Entrypoint.
Starts:
  1. Cross-Exchange Sensory Cortex (Binance + Bybit/OKX Perpetuals Live WebSockets)
  2. Zero-Copy Conflating Memory Ring + CRC32 Deterministic Event Journal
  3. Hierarchical Alpha Brain (Hurst Regime + 3 Pods + ONNX C++ Meta-Labeler)
  4. Portfolio & Correlation Risk Firewall (35% BTC Beta Cap, 2.5x Friction Gate)
  5. Smart Maker Execution Engine (POST_ONLY Peg + Microsecond Toxic-Flow Shield)
  6. Out-of-Band Survival Sentinel OS Subprocess
  7. Real-Time Web Cockpit bound to 0.0.0.0:8080
"""

from aiohttp import web
from aegis.config import EngineConfig
from aegis.engine import AegisQuantEngine, create_web_app


def main() -> None:
    cfg = EngineConfig()
    engine = AegisQuantEngine(cfg)
    app = create_web_app(engine)
    print(f"[AEGIS-QUANT] Booting Institutional Cockpit on http://{cfg.host}:{cfg.port} (Mode={cfg.mode.value})", flush=True)
    web.run_app(app, host=cfg.host, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
