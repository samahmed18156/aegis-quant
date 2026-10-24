#!/usr/bin/env python3
"""
AEGIS-QUANT v3.0.3 — Live Trading & Telemetry Cockpit Entrypoint.

Starts:
  1. Cross-Exchange Sensory Cortex (Binance + Bybit perpetual WebSockets)
  2. Conflating memory ring + CRC32 deterministic event journal
  3. Hierarchical alpha brain (regime classifier + 3 pods + ONNX meta-labeler)
  4. Portfolio risk firewall (beta cap, friction gate, drawdown throttle, fail-closed gate)
  5. Smart execution engine (post-only pegging, toxic-flow shield, hedge state machine)
  6. Out-of-band survival sentinel subprocess
  7. Real-time web cockpit

Binding:
  * Loopback (127.0.0.1) on a normal machine.
  * 0.0.0.0 automatically inside a container / PaaS (Render, Fly, Railway, Heroku, Docker).
  * A public bind REQUIRES a strong AEGIS_PIN, or the app refuses to start.

  v3.0.2 fixes a real production failure: the app bound 127.0.0.1 on Render because
  only a literal RENDER env var was checked. Render's port scan then failed with
  "Detected open ports on localhost". Detection now uses many independent signals,
  and the chosen bind is logged on every boot.
"""
from __future__ import annotations

import os

from aiohttp import web

from aegis.config import EngineConfig, _is_paas
from aegis.engine import AegisQuantEngine, VERSION_TAG, create_web_app

TAG = f"[AEGIS-QUANT v{VERSION_TAG}]"


def _build_config() -> EngineConfig:
    """Build config with a human-readable error if the PIN is invalid."""
    try:
        return EngineConfig()
    except Exception as exc:  # pydantic ValidationError from the PIN validator
        msg = str(exc)
        if "PIN" in msg or "pin" in msg.lower():
            raise SystemExit(
                "\nSECURITY: AEGIS_PIN is invalid.\n"
                "  Required: at least 8 characters, containing BOTH a letter and a digit.\n"
                "  Rejected: common defaults such as 2468 / 12345678 / 00000000.\n"
                "  Example: AEGIS_PIN=Xk7mQp2vLr9t\n\n"
                "  Details: " + msg + "\n"
            )
        raise


def main() -> None:
    cfg = _build_config()
    paas = _is_paas()

    # ------------------------------------------------------------------
    # v3.0.2 bind diagnostics — always logged, never silent
    # ------------------------------------------------------------------
    print(
        f"{TAG} bind={cfg.host}:{cfg.port}  mode={cfg.mode.value}  "
        f"paas_detected={paas}  AEGIS_HOST={os.getenv('AEGIS_HOST', '<unset>')}  "
        f"PORT={os.getenv('PORT', '<unset>')}",
        flush=True,
    )

    # Fail loudly BEFORE binding if a public port is requested without a PIN.
    if cfg.requires_public_pin():
        raise SystemExit(
            f"\nSECURITY: AEGIS_HOST={cfg.host} (public bind) requires AEGIS_PIN with\n"
            "8+ characters, at least one letter and one digit.\n"
            "Set AEGIS_PIN in your environment, or use AEGIS_HOST=127.0.0.1\n"
            "for local-only access.\n"
        )

    # Warn (but do not abort) if we look containerised yet chose loopback.
    if paas and cfg.host in ("127.0.0.1", "localhost"):
        print(
            f"{TAG} *** WARNING: binding LOOPBACK on a container platform. ***\n"
            "    The process will start, but the platform health check will FAIL\n"
            "    ('no open ports detected on 0.0.0.0').\n"
            "    Fix: set AEGIS_HOST=0.0.0.0 in the platform environment.",
            flush=True,
        )

    engine = AegisQuantEngine(cfg)
    app = create_web_app(engine)

    ts = engine._training_state()
    if ts["shadow_only"]:
        print(f"{TAG} *** SHADOW-ONLY *** {ts['warning']}", flush=True)
    else:
        print(
            f"{TAG} model TRAINED (AUC={ts['validation_auc']}, {ts['data_range']})",
            flush=True,
        )
    if not engine.controls_enabled:
        print(f"{TAG} operator controls LOCKED (no AEGIS_PIN configured)", flush=True)
    if ts.get("low_auc"):
        print(
            f"{TAG} model CV AUC {ts.get('cv_auc')} is below {ts.get('min_acceptable_auc')} "
            "-> refused. No real orders will be placed.",
            flush=True,
        )

    web.run_app(app, host=cfg.host, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
