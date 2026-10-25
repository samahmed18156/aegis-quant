from __future__ import annotations

import json
import sqlite3
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple


@dataclass
class DollarBar:
    symbol: str
    ts_ns: int
    open: float
    high: float
    low: float
    close: float
    volume_base: float
    dollar_volume: float
    buy_dollar_volume: float
    sell_dollar_volume: float
    imbalance_ratio: float
    vwap: float


@dataclass
class MarketStateSlot:
    """
    Pre-allocated LMAX-style Conflating Memory Slot per symbol.
    Sensory Cortex overwrites the slot atomically on each valid L2/Trade/Derivatives tick;
    Alpha Brain reads the latest coherent snapshot with zero FIFO queue backlog.
    """
    symbol: str
    seq_id: int = 0
    last_consumed_seq: int = 0
    exchange_ts_ms: float = 0.0
    recv_ts_ns: int = 0
    feed_latency_ms: float = 0.0
    resyncing: bool = False

    # Spot & Perpetual Top-of-Book / L2 Depth
    spot_bid: float = 0.0
    spot_ask: float = 0.0
    spot_bid_qty: float = 0.0
    spot_ask_qty: float = 0.0

    perp_bid: float = 0.0
    perp_ask: float = 0.0
    perp_bid_qty: float = 0.0
    perp_ask_qty: float = 0.0

    # Top-5 L2 Book levels [(price, size), ...]
    bids_l5: List[Tuple[float, float]] = field(default_factory=list)
    asks_l5: List[Tuple[float, float]] = field(default_factory=list)

    # Microstructure Physics
    mid_price: float = 0.0
    microprice: float = 0.0
    spread_bps: float = 0.0
    microprice_skew_bps: float = 0.0
    book_imbalance_l5: float = 0.0  # [-1.0, +1.0]

    # Cont-Kukanov-Stoikov Order Flow Imbalance (OFI)
    ofi_raw: float = 0.0
    ofi_ewma: float = 0.0
    ofi_var: float = 1.0
    ofi_z: float = 0.0

    # v3.0.5: monotonic aggressor-side traded volume (USD). Never decayed, so the
    # EMS can difference two ticks and get the exact volume that executed on each
    # side — the only honest way to model maker queue consumption.
    bid_trade_usd: float = 0.0   # aggressor SELL: trades that hit the bid
    ask_trade_usd: float = 0.0   # aggressor BUY:  trades that lift the ask
    trade_data_available: bool = False   # False on degraded feeds (no live trade prints)
    last_trade_ts: float = 0.0

    # Dual Cumulative Volume Delta (Spot vs Perp)
    spot_cvd_rolling: float = 0.0
    perp_cvd_rolling: float = 0.0
    cvd_divergence: float = 0.0     # Positive = Spot buying absorbing Perp selling

    # Crypto Derivatives Positioning X-Ray
    open_interest_contracts: float = 0.0
    open_interest_usd: float = 0.0
    oi_baseline_usd: float = 0.0
    oi_delta_pct: float = 0.0
    funding_rate_8h: float = 0.0    # e.g., 0.0001 = 0.01% per 8h
    funding_apr_pct: float = 0.0    # Annualized carry %
    basis_bps: float = 0.0          # (Perp Mid - Spot Mid) / Spot Mid * 10_000

    # Real-Time Liquidation Intensity (Rolling 60s USD)
    liq_long_usd_60s: float = 0.0
    liq_short_usd_60s: float = 0.0

    # 24h Liquidity & Volatility Stats
    quote_volume_24h_usd: float = 0.0
    price_change_24h_pct: float = 0.0
    liquidity_score: float = 0.0

    # Statistical & Regime State
    hurst_exponent: float = 0.50
    realized_vol_annual: float = 0.45
    vol_zscore: float = 0.0
    btc_beta: float = 1.0
    regime: str = "QUIET_RANGE"

    # Rolling ring buffers for zero-copy fast math
    mid_history: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=360))
    dollar_bars: Deque[DollarBar] = field(default_factory=lambda: deque(maxlen=240))


class ConflatingMemoryRing:
    """
    Single-writer per feed / single-reader deterministic memory bus.
    Eliminates stale RabbitMQ/Redis FIFO queue lag during high-volatility spikes.
    """

    def __init__(self) -> None:
        self.slots: Dict[str, MarketStateSlot] = {}
        self.total_events_ingested: int = 0
        self.total_ticks_conflated: int = 0

    def get_or_create(self, symbol: str) -> MarketStateSlot:
        slot = self.slots.get(symbol)
        if slot is None:
            slot = MarketStateSlot(symbol=symbol)
            self.slots[symbol] = slot
        return slot

    def publish_update(self, symbol: str) -> MarketStateSlot:
        slot = self.get_or_create(symbol)
        slot.seq_id += 1
        self.total_events_ingested += 1
        return slot

    def read_coherent_snapshot(self) -> List[MarketStateSlot]:
        ready: List[MarketStateSlot] = []
        for slot in self.slots.values():
            if slot.mid_price <= 0 or slot.resyncing:
                continue
            delta = slot.seq_id - slot.last_consumed_seq
            if delta > 1:
                self.total_ticks_conflated += (delta - 1)
            slot.last_consumed_seq = slot.seq_id
            ready.append(slot)
        return ready


@dataclass
class JournalEntry:
    seq: int
    ts_ns: int
    event_type: str
    symbol: str
    payload: Dict[str, Any]
    crc32: str = ""

    def compute_crc(self) -> str:
        canonical = f"{self.seq}|{self.ts_ns}|{self.event_type}|{self.symbol}|{json.dumps(self.payload, sort_keys=True)}"
        return f"{zlib.crc32(canonical.encode('utf-8')) & 0xffffffff:08x}"


class EventJournal:
    """
    Append-only deterministic event log + SQLite state audit database.
    Enables byte-for-byte Time-Travel Replay & independent Sentinel inspection.
    """

    def __init__(self, journal_dir: Path, sqlite_path: Path) -> None:
        self.journal_dir = journal_dir
        self.sqlite_path = sqlite_path
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        session_tag = time.strftime("%Y%m%d")
        self.active_log_path = self.journal_dir / f"events_{session_tag}.ndjson"
        self.seq: int = 0
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=250)
        self._log_fh = open(self.active_log_path, "a", encoding="utf-8", buffering=1)
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fills (
                    fill_id TEXT PRIMARY KEY,
                    client_order_id TEXT NOT NULL,
                    ts_ns INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    pod TEXT NOT NULL,
                    side TEXT NOT NULL,
                    liquidity TEXT NOT NULL,
                    qty REAL NOT NULL,
                    price REAL NOT NULL,
                    notional_usd REAL NOT NULL,
                    fee_usd REAL NOT NULL,
                    realized_pnl_usd REAL NOT NULL,
                    meta_prob REAL NOT NULL,
                    regime TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS markouts (
                    fill_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    pod TEXT NOT NULL,
                    side TEXT NOT NULL,
                    fill_price REAL NOT NULL,
                    ts_fill REAL NOT NULL,
                    m_1s_bps REAL,
                    m_5s_bps REAL,
                    m_15s_bps REAL,
                    m_60s_bps REAL,
                    m_300s_bps REAL,
                    exit_bps REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS risk_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_sec REAL NOT NULL,
                    equity_usd REAL NOT NULL,
                    high_water_24h REAL NOT NULL,
                    drawdown_24h_pct REAL NOT NULL,
                    gross_notional_usd REAL NOT NULL,
                    net_btc_beta_pct REAL NOT NULL,
                    open_positions INTEGER NOT NULL,
                    resting_orders INTEGER NOT NULL,
                    sentinel_ok INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def append(
        self,
        event_type: str,
        symbol: str,
        payload: Dict[str, Any],
        ts_ns: Optional[int] = None,
    ) -> JournalEntry:
        self.seq += 1
        now_ns = ts_ns if ts_ns is not None else time.time_ns()
        entry = JournalEntry(
            seq=self.seq,
            ts_ns=now_ns,
            event_type=event_type,
            symbol=symbol,
            payload=payload,
        )
        entry.crc32 = entry.compute_crc()
        record = asdict(entry)
        self.recent_events.appendleft(record)
        self._log_fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        return entry

    def record_fill_sql(self, row: Dict[str, Any]) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO fills (
                    fill_id, client_order_id, ts_ns, symbol, venue, pod, side,
                    liquidity, qty, price, notional_usd, fee_usd,
                    realized_pnl_usd, meta_prob, regime
                ) VALUES (
                    :fill_id, :client_order_id, :ts_ns, :symbol, :venue, :pod, :side,
                    :liquidity, :qty, :price, :notional_usd, :fee_usd,
                    :realized_pnl_usd, :meta_prob, :regime
                )
                """,
                row,
            )
            conn.commit()

    def upsert_markout_sql(self, row: Dict[str, Any]) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO markouts (
                    fill_id, symbol, pod, side, fill_price, ts_fill,
                    m_1s_bps, m_5s_bps, m_15s_bps, m_60s_bps, m_300s_bps, exit_bps
                ) VALUES (
                    :fill_id, :symbol, :pod, :side, :fill_price, :ts_fill,
                    :m_1s_bps, :m_5s_bps, :m_15s_bps, :m_60s_bps, :m_300s_bps, :exit_bps
                )
                """,
                row,
            )
            conn.commit()

    def record_risk_snapshot(self, snap: Dict[str, Any]) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO risk_snapshots (
                    ts_sec, equity_usd, high_water_24h, drawdown_24h_pct,
                    gross_notional_usd, net_btc_beta_pct, open_positions,
                    resting_orders, sentinel_ok
                ) VALUES (
                    :ts_sec, :equity_usd, :high_water_24h, :drawdown_24h_pct,
                    :gross_notional_usd, :net_btc_beta_pct, :open_positions,
                    :resting_orders, :sentinel_ok
                )
                """,
                snap,
            )
            conn.commit()

    @staticmethod
    def replay_file(path: Path) -> Iterator[JournalEntry]:
        """Deterministic verified journal reader that checks CRC32 integrity on every frame."""
        if not path.exists():
            return
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                entry = JournalEntry(
                    seq=raw["seq"],
                    ts_ns=raw["ts_ns"],
                    event_type=raw["event_type"],
                    symbol=raw["symbol"],
                    payload=raw["payload"],
                    crc32=raw.get("crc32", ""),
                )
                expected = entry.compute_crc()
                if entry.crc32 and entry.crc32 != expected:
                    raise ValueError(f"Journal CRC32 mismatch at seq={entry.seq}: {entry.crc32} != {expected}")
                yield entry

    def close(self) -> None:
        try:
            self._log_fh.flush()
            self._log_fh.close()
        except Exception:
            pass
