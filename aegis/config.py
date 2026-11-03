from __future__ import annotations

import os
import re
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
JOURNAL_DIR = DATA_DIR / "journal"
MODELS_DIR = BASE_DIR / "models"
UI_DIR = BASE_DIR / "ui"

for _d in (DATA_DIR, JOURNAL_DIR, MODELS_DIR, UI_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv_file(BASE_DIR / ".env")


# Environment variables that managed platforms inject into the container.
# Render alone uses many; checking only a literal "RENDER" proved unreliable in production.
_PAAS_MARKERS = (
    "RENDER", "RENDER_SERVICE_ID", "RENDER_SERVICE_NAME", "RENDER_EXTERNAL_URL",
    "RENDER_EXTERNAL_HOSTNAME", "RENDER_INSTANCE_ID", "RENDER_GIT_COMMIT",
    "FLY_APP_NAME", "FLY_REGION", "RAILWAY_ENVIRONMENT", "RAILWAY_PROJECT_ID",
    "DYNO", "KINSTA_APP_NAME",
    "KUBERNETES_SERVICE_HOST", "AWS_EXECUTION_ENV", "WEBSITE_SITE_NAME",
)


def _is_paas() -> bool:
    """Detect managed/containerised hosts that REQUIRE binding to 0.0.0.0.

    v3.0.2 fix: the original check only looked for a literal RENDER variable.
    On the real Render service that variable was absent, so the app fell back to
    the safe 127.0.0.1 default and Render's port scan failed with:
        "Detected open ports on localhost -- did you mean to bind one of these to 0.0.0.0?"

    Binding localhost inside a container is ALWAYS wrong: the reverse proxy cannot
    reach loopback. So we use several independent signals.
    """
    if any(os.getenv(k) for k in _PAAS_MARKERS):
        return True
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    # A managed host always injects PORT. Locally PORT is normally unset (we default to 8080).
    if os.getenv("PORT"):
        return True
    return False


def _default_host() -> str:
    """Explicit AEGIS_HOST wins; otherwise PaaS/container => 0.0.0.0, local => 127.0.0.1."""
    explicit = (os.getenv("AEGIS_HOST") or "").strip()
    if explicit:
        return explicit
    return "0.0.0.0" if _is_paas() else "127.0.0.1"


class ExecutionMode(str, Enum):
    PAPER_LIVE = "PAPER_LIVE"      # Real live exchange WS feeds + simulated queue/maker execution
    TESTNET = "TESTNET"            # Real Testnet REST/WS order execution (Binance/Bybit Testnet)
    MAINNET = "MAINNET"            # Real Mainnet REST/WS execution (requires valid keys + Sentinel active)


class VenueChoice(str, Enum):
    BOTH = "BOTH"
    BINANCE = "BINANCE"
    BYBIT = "BYBIT"


class ExchangeCredentials(BaseModel):
    binance_api_key: str = Field(default_factory=lambda: os.getenv("BINANCE_API_KEY", ""))
    binance_api_secret: str = Field(default_factory=lambda: os.getenv("BINANCE_API_SECRET", ""))
    bybit_api_key: str = Field(default_factory=lambda: os.getenv("BYBIT_API_KEY", ""))
    bybit_api_secret: str = Field(default_factory=lambda: os.getenv("BYBIT_API_SECRET", ""))
    # Independent restricted API keys for the out-of-band Sentinel daemon (Cancel + Reduce-Only ONLY)
    sentinel_binance_key: str = Field(default_factory=lambda: os.getenv("SENTINEL_BINANCE_KEY", ""))
    sentinel_binance_secret: str = Field(default_factory=lambda: os.getenv("SENTINEL_BINANCE_SECRET", ""))
    sentinel_bybit_key: str = Field(default_factory=lambda: os.getenv("SENTINEL_BYBIT_KEY", ""))
    sentinel_bybit_secret: str = Field(default_factory=lambda: os.getenv("SENTINEL_BYBIT_SECRET", ""))

    def masked_summary(self) -> Dict[str, str]:
        def _mask(val: str) -> str:
            if not val:
                return "NOT_SET"
            if len(val) <= 8:
                return "****"
            return f"{val[:4]}...{val[-4:]}"

        return {
            "binance_api_key": _mask(self.binance_api_key),
            "bybit_api_key": _mask(self.bybit_api_key),
            "sentinel_binance_key": _mask(self.sentinel_binance_key),
            "sentinel_bybit_key": _mask(self.sentinel_bybit_key),
            "binance_configured": str(bool(self.binance_api_key and self.binance_api_secret)),
            "bybit_configured": str(bool(self.bybit_api_key and self.bybit_api_secret)),
        }


class RiskInvariants(BaseModel):
    """Hard-coded Risk Firewall & Sentinel invariants. Strategy code cannot override ceilings."""
    initial_equity_usd: float = float(os.getenv("AEGIS_INITIAL_EQUITY", "10000.0"))
    max_open_pairs: int = 3
    max_account_leverage: float = 1.5
    max_single_position_pct: float = 0.18
    max_net_btc_beta_pct: float = 0.12
    max_daily_drawdown_pct: float = 0.030
    drawdown_throttle_start_pct: float = 0.015
    min_edge_to_friction_ratio: float = 2.5
    max_feed_staleness_ms: float = 2500.0
    max_spread_bps: float = 12.0
    damped_kelly_fraction: float = 0.25
    catastrophic_stop_pct: float = 0.022
    dcp_deadman_timeout_sec: int = 10


class EMSConfig(BaseModel):
    maker_fee_bps: float = 1.0
    taker_fee_bps: float = 5.5
    repeg_drift_bps: float = 2.2
    max_resting_sec: float = 22.0
    # DEPRECATED (v3.0.5): retained so existing configs keep loading. Displayed
    # top-of-book size churns constantly on a live feed, so cancelling on a 65% drop
    # measured noise, not toxicity. Queue consumption is now derived from real
    # aggressor trade volume (see ems.on_market_tick). Do not reintroduce this as a
    # cancel trigger.
    toxic_queue_depletion_ratio: float = 0.65
    toxic_btc_impulse_bps: float = 10.0
    toxic_microprice_flip_bps: float = 3.2
    # Hedge leg risk (v3.0): primary-filled -> post-only hedge -> taker fallback -> flatten primary
    hedge_post_only_timeout_sec: float = 5.0
    hedge_taker_fallback: bool = True
    hedge_max_retry: int = 2


class ScannerConfig(BaseModel):
    universe_size: int = 20
    refresh_interval_sec: float = 90.0
    min_quote_volume_24h_usd: float = 25_000_000.0
    excluded_bases: List[str] = Field(
        default_factory=lambda: [
            "USDC", "FDUSD", "USDE", "TUSD", "DAI", "BUSD", "USD1",
            "USDP", "EUR", "GBP", "PAXG", "XUSD", "PYUSD", "USDT",
            "PUMP", "PEPE", "SHIB", "BONK", "FLOKI", "WIF", "MEME",
            "TRUMP", "MELANIA", "FARTCOIN", "PNUT", "DOGS", "NOT",
            "STRK", "ENA", "WLD", "ZEC", "HYPE",
        ]
    )


def pin_problem(pin: str) -> str:
    """Return "" if the PIN is acceptable, else a short human reason.

    v3.0.9: this NEVER raises. A malformed PIN must lock the operator controls,
    not crash the service — a crash is reported by Render as "No open ports
    detected", which hides the real cause and takes public viewing down with it.
    """
    pin = (pin or "").strip()
    if not pin:
        return "AEGIS_PIN is not set"
    if len(pin) < 8:
        return "AEGIS_PIN must be at least 8 characters"
    if pin in ("2468", "00000000", "12345678", "password"):
        return "AEGIS_PIN is a common/default value"
    if not any(c.isalpha() for c in pin) or not any(c.isdigit() for c in pin):
        return "AEGIS_PIN must contain at least one letter and one digit"
    return ""


class SecurityConfig(BaseModel):
    """v3.0 Security hardening. Fail-closed by default."""
    bind_host: str = Field(default_factory=_default_host, validate_default=True)
    admin_pin: str = Field(default_factory=lambda: os.getenv("AEGIS_PIN", ""), validate_default=True)
    pin_min_length: int = 8
    cors_allowed_origin: str = Field(default_factory=lambda: os.getenv("AEGIS_CORS_ORIGIN", ""))
    cors_allowed_origins_csv: str = Field(default_factory=lambda: os.getenv("AEGIS_CORS_ORIGINS", ""))
    rate_limit_requests_per_min: int = 60
    pin_lockout_attempts: int = 5
    pin_lockout_window_sec: int = 300
    require_https_public_bind: bool = True

    @field_validator("admin_pin", mode="after")
    @classmethod
    def _validate_pin(cls, v: str) -> str:
        # v3.0.9: no raising. Weak/absent PIN => controls locked, service stays up.
        return (v or "").strip()


class EngineConfig(BaseModel):
    mode: ExecutionMode = ExecutionMode(os.getenv("AEGIS_MODE", "PAPER_LIVE"))
    primary_venue: VenueChoice = VenueChoice(os.getenv("AEGIS_VENUE", "BOTH"))
    host: str = Field(default_factory=_default_host, validate_default=True)
    port: int = Field(default_factory=lambda: int(os.getenv("PORT", os.getenv("AEGIS_PORT", "8080"))))
    admin_pin: str = Field(default_factory=lambda: os.getenv("AEGIS_PIN", ""), validate_default=True)

    @field_validator("admin_pin", mode="after")
    @classmethod
    def _validate_pin_engine(cls, v: str) -> str:
        # v3.0.9: same rules as SecurityConfig, enforced via pin_status() at use
        # time instead of raising at import/config time.
        return (v or "").strip()
    upstash_redis_url: str = Field(default_factory=lambda: os.getenv("UPSTASH_REDIS_REST_URL", ""))
    upstash_redis_token: str = Field(default_factory=lambda: os.getenv("UPSTASH_REDIS_REST_TOKEN", ""))
    decision_interval_ms: int = 1000
    meta_prob_threshold: float = 0.60
    model_stale_after_days: int = 30
    pod_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "LIQ_EXHAUSTION": 1.15,
            "CROSS_SECTIONAL_PAIRS": 1.10,
            "FUNDING_CARRY_TILT": 0.70,
        }
    )
    credentials: ExchangeCredentials = Field(default_factory=ExchangeCredentials)
    risk: RiskInvariants = Field(default_factory=RiskInvariants)
    ems: EMSConfig = Field(default_factory=EMSConfig)
    scanner: ScannerConfig = Field(default_factory=ScannerConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    data_dir: Path = DATA_DIR

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "aegis_state.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "cloud_checkpoint.json"

    @property
    def heartbeat_path(self) -> Path:
        return self.data_dir / "engine_heartbeat.json"

    @property
    def killswitch_path(self) -> Path:
        return self.data_dir / "KILL_SWITCH_ACTIVE"

    @property
    def model_meta_path(self) -> Path:
        return MODELS_DIR / "meta_labeler_meta.json"

    @property
    def onnx_path(self) -> Path:
        return MODELS_DIR / "meta_labeler.onnx"

    def is_public_bind(self) -> bool:
        return self.host in ("0.0.0.0", "", "*") or self.host.startswith("0.0.0.0")

    def pin_status(self) -> str:
        """'OK' | 'MISSING' | 'WEAK' — the operator-controls state."""
        pin = (self.admin_pin or "").strip()
        if not pin:
            return "MISSING"
        return "OK" if not pin_problem(pin) else "WEAK"

    def pin_problem_reason(self) -> str:
        return pin_problem(self.admin_pin)

    def controls_enabled(self) -> bool:
        return self.pin_status() == "OK"

    def requires_public_pin(self) -> bool:
        """True when a public bind is running in read-only lockdown.

        v3.0.9: this is now a REPORTING predicate, not a fatal condition. Public
        viewing is a product requirement; only the controls are locked.
        """
        return self.is_public_bind() and self.pin_status() != "OK"

    def cors_origin(self) -> str:
        if self.security.cors_allowed_origin:
            return self.security.cors_allowed_origin
        if self.security.cors_allowed_origins_csv:
            return self.security.cors_allowed_origins_csv.split(",")[0].strip()
        return ""
