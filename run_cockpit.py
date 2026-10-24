#!/usr/bin/env python3
"""
AEGIS-QUANT v3.0 — Live Trading & Telemetry Cockpit Entrypoint.

Starts:
  1. Cross-Exchange Sensory Cortex (Binance + Bybit perpetual WebSockets)
  2. Conflating memory ring + CRC32 deterministic event journal
  3. Hierarchical alpha brain (regime classifier + 3 pods + ONNX meta-labeler)
  4. Portfolio risk firewall (beta cap, friction gate, drawdown throttle, fail-closed gate)
  5. Smart execution engine (post-only pegging, toxic-flow shield, hedge state machine)
  6. Out-of-band survival sentinel subprocess
  7. Real-time web cockpit

Binding: 127.0.0.1 by default. A public bind (0.0.0.0) REQUIRES a strong AEGIS_PIN,
otherwise the app refuses to start. That is intentional.
"""
from __future__ import annotations

from aiohttp import web

from aegis.config import EngineConfig
from aegis.engine import AegisQuantEngine, create_web_app


def _build_config():
    """Build config with a human-readable error if the PIN is invalid."""
    try:
        return EngineConfig()
    except Exception as exc:  # pydantic ValidationError from SecurityConfig
        msg = str(exc)
        if "AEGIS_PIN" in msg or "pin" in msg.lower():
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

    # v3.0 (6.1): fail here, loudly, before binding a public port without a PIN.
    if cfg.requires_public_pin():
        raise SystemExit(
            "SECURITY: AEGIS_HOST={host} (public bind) requires AEGIS_PIN with 8+ characters,\n"
            "at least one letter and one digit.\n"
            "Set AEGIS_PIN in your environment (.env), or use AEGIS_HOST=127.0.0.1\n"
            "for local-only access.".format(host=cfg.host)
        )

    engine = AegisQuantEngine(cfg)
    app = create_web_app(engine)

    ts = engine._training_state()
    print(f"[AEGIS-QUANT v3.0] http://{cfg.host}:{cfg.port}  mode={cfg.mode.value}", flush=True)
    if ts["shadow_only"]:
        print(f"[AEGIS-QUANT v3.0] *** SHADOW-ONLY *** {ts['warning']}", flush=True)
    else:
        print(f"[AEGIS-QUANT v3.0] model TRAINED (AUC={ts['validation_auc']}, {ts['data_range']})", flush=True)
    if not engine.controls_enabled:
        print("[AEGIS-QUANT v3.0] operator controls LOCKED (no AEGIS_PIN configured)", flush=True)

    web.run_app(app, host=cfg.host, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
