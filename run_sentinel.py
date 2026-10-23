#!/usr/bin/env python3
"""
Standalone Out-of-Band Survival Process ("The Parachute" — Pillar 6).
Runs completely outside the main trading engine process loop.
Monitors main engine heartbeat & 24h equity drawdown, enforcing hard Kill-Switch
and native Bybit V5 Disconnect-Cancel-All (DCP) refreshes.
"""

import asyncio
from aegis.config import EngineConfig
from aegis.sentinel import OutOfBandSentinel


def main() -> None:
    cfg = EngineConfig()
    sentinel = OutOfBandSentinel(cfg)
    asyncio.run(sentinel.run_forever(poll_sec=2.0))


if __name__ == "__main__":
    main()
