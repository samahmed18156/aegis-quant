from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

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
    max_open_pairs: int = 3                           # Concentrates capital into Top-3 A++ ONNX pairs (2 in $150 Micro Mode)
    max_account_leverage: float = 1.5                 # Conservative gross notional ceiling
    max_single_position_pct: float = 0.16             # Allows clean $22-$25 legs on $150 Micro Mode & tight sizing on $10k
    max_net_btc_beta_pct: float = 0.12                # Strict ±12% Market-Neutral Beta Firewall (blocks naked directional risk!)
    max_daily_drawdown_pct: float = 0.030             # 3.0% 24h loss triggers automatic Sentinel Kill-Switch
    drawdown_throttle_start_pct: float = 0.015        # Scale Kelly down linearly starting at 1.5% drawdown
    min_edge_to_friction_ratio: float = 2.5           # Expected edge bps MUST exceed 2.5x round-trip friction
    max_feed_staleness_ms: float = 2500.0             # Block new risk if market packet lag exceeds threshold
    max_spread_bps: float = 12.0                      # Reject illiquid books wider than 12 bps
    damped_kelly_fraction: float = 0.25               # Quarter-Kelly sizing discipline
    catastrophic_stop_pct: float = 0.022              # Mandatory exchange-side STOP_MARKET (reduceOnly=True)
    dcp_deadman_timeout_sec: int = 10                 # Native Exchange Disconnect Cancel Protection window


class EMSConfig(BaseModel):
    maker_fee_bps: float = 1.0                        # 0.01% maker limit fee (0.00% on VIP/promos)
    taker_fee_bps: float = 5.5                        # 0.055% taker market fee (Bybit/Binance standard)
    repeg_drift_bps: float = 2.2                      # Re-peg passive order if microprice drifts > 2.2 bps
    max_resting_sec: float = 22.0                     # Cancel un-filled passive maker intent if edge expires
    toxic_queue_depletion_ratio: float = 0.65         # Cancel immediately if >65% top queue vanishes
    toxic_btc_impulse_bps: float = 10.0               # Cancel alt limit if BTC moves >10 bps against order in 500ms
    toxic_microprice_flip_bps: float = 3.2            # Cancel if local Microprice skew flips violently against side


class ScannerConfig(BaseModel):
    universe_size: int = 20                           # Dynamic Top-20 Liquid USDT Perps
    refresh_interval_sec: float = 90.0                # Re-rank Top-20 liquidity scanner every 90s
    min_quote_volume_24h_usd: float = 25_000_000.0    # Filter thin coins < $25M daily turnover
    excluded_bases: List[str] = Field(
        default_factory=lambda: [
            "USDC", "FDUSD", "USDE", "TUSD", "DAI", "BUSD", "USD1",
            "USDP", "EUR", "GBP", "PAXG", "XUSD", "PYUSD", "USDT",
            "PUMP", "PEPE", "SHIB", "BONK", "FLOKI", "WIF", "MEME",
            "TRUMP", "MELANIA", "FARTCOIN", "PNUT", "DOGS", "NOT",
            "STRK", "ENA", "WLD", "ZEC", "HYPE",
        ]
    )


class EngineConfig(BaseModel):
    mode: ExecutionMode = ExecutionMode(os.getenv("AEGIS_MODE", "PAPER_LIVE"))
    primary_venue: VenueChoice = VenueChoice(os.getenv("AEGIS_VENUE", "BOTH"))
    host: str = os.getenv("AEGIS_HOST", "0.0.0.0")
    port: int = Field(default_factory=lambda: int(os.getenv("PORT", os.getenv("AEGIS_PORT", "8080"))))
    admin_pin: str = Field(default_factory=lambda: os.getenv("AEGIS_PIN", "2468"))
    upstash_redis_url: str = Field(default_factory=lambda: os.getenv("UPSTASH_REDIS_REST_URL", ""))
    upstash_redis_token: str = Field(default_factory=lambda: os.getenv("UPSTASH_REDIS_REST_TOKEN", ""))
    decision_interval_ms: int = 1000                  # Conflated deterministic brain evaluation cadence
    meta_prob_threshold: float = 0.60                 # Sniper threshold: only high-conviction A+ ONNX setups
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
