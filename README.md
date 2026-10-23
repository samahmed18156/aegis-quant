# AEGIS-QUANT v2.0 — Event-Sourced Cross-Exchange Microstructure & Execution Engine

An institutional-grade crypto trading bot & real-time telemetry cockpit built around **Market Microstructure Physics**, **Deterministic Event Sourcing**, **Calibrated ONNX Meta-Labeling**, **Maker Execution with Microsecond Toxic-Flow Protection**, and an **Out-of-Band Survival Watchdog**.

---

## Architecture Overview (All 7 Pillars Implemented)

```text
         [ CROSS-EXCHANGE MESH: Binance USD-M + Bybit V5 / OKX Perps ]
           │  │                                       ▲    │
  Public   │  │ Derivatives & Book        Idempotent  │    │ Private WS
  WS Feeds │  │ (L2, Trades, OI,          REST/WS API │    │ (Fills, Pos,
           ▼  ▼  Funding, Liquidations)   + DCP 10s   │    ▼  Balances)
┌────────────────────────────────────┐   ┌────────────┴─────────────────┐
│ 1. SENSORY CORTEX (aegis/sensory)  │   │ 5. SMART EXECUTION (aegis/ems│
│ • Dynamic Top-20 Liquid Scanner    │   │ • POST_ONLY Microprice Peg   │
│ • Microprice, OFI, Spot/Perp CVD   │   │ • Toxic-Flow Cancel Shield   │
│ • Dollar-Imbalance Bars + OI/Fund  │   │ • Confirmed-Fill State Only  │
└─────────────────┬──────────────────┘   └────────────▲─────────────────┘
                  │ Zero-Copy Slot Update             │ Approved Intent
                  ▼                                   │
┌─────────────────────────────────────────────────────┴─────────────────┐
│ 2. CONFLATING MEMORY RING & CRC32 EVENT JOURNAL (aegis/journal.py)    │
│ • Zero stale FIFO backlog + Bit-exact CRC32 verified disk replay      │
└────────────┬────────────────────────────────────────▲─────────────────┘
             │ Latest Coherent Market State           │
             ▼                                        │
┌────────────────────────────────────┐   ┌────────────┴─────────────────┐
│ 3. HIERARCHICAL BRAIN (aegis/brain)│   │ 4. PORTFOLIO & RISK FIREWALL │
│ • Hurst H + Parkinson Vol Regime   │   │ • ±35% Net BTC Beta Ceiling  │
│ • 3 Orthogonal Alpha Pods          ├──►│ • Edge >= 2.5x Friction Gate │
│ • ONNX C++ Meta-Labeler (<40 µs)   │   │ • Rolling 24h DD Throttle    │
└─────────────────┬──────────────────┘   └────────────┬─────────────────┘
                  │                                   │
                  ▼                                   ▼
┌───────────────────────────────────────────────────────────────────────┐
│ 6 & 7. SENTINEL PARACHUTE + MARKOUT TELEMETRY (sentinel / telemetry)  │
│ • Independent OS Watchdog Daemon • Native Bybit DCP Dead-Man's Switch │
│ • +1s/+5s/+15s/+60s/+300s Fill Markouts & Auto 0.0x Shadow Quarantine │
└───────────────────────────────────────────────────────────────────────┘
```

---

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `aegis/config.py` | Typed `Pydantic` configuration, `.env` vault loader, and hard risk invariants |
| `aegis/scanner.py` | Dynamic **Top-20 Liquid USDT Perpetuals** liquidity, spread, OI & funding scanner |
| `aegis/connectors/binance.py` | Production Binance USD-M + Spot connector with `clientOrderId` idempotency & auto geo-bridge |
| `aegis/connectors/bybit.py` | Production Bybit Unified V5 connector with `PostOnly`, `reduceOnly` stops & native `DCP` Dead-Man's Switch |
| `aegis/sensory.py` | **Pillar 1:** Real-time Microprice, Cont-Kukanov-Stoikov OFI, Spot/Perp CVD Divergence, Dollar Bars |
| `aegis/journal.py` | **Pillar 2:** Zero-copy LMAX-style Conflating Memory Ring + CRC32-verified Event Journal & SQLite WAL store |
| `aegis/brain.py` | **Pillar 3:** Hurst/Parkinson Regime Classifier + 3 Orthogonal Alpha Pods + ONNX Runtime Meta-Labeler & Quarter-Kelly |
| `aegis/risk.py` | **Pillar 4:** Portfolio Net BTC Beta Firewall (`±35%`), `2.5x` Friction Gate, Stale Feed Lock, Drawdown Throttle |
| `aegis/ems.py` | **Pillar 5:** `POST_ONLY` Maker Pegging, Microsecond Toxic-Flow Cancel Shield, Confirmed-Fill State Machine |
| `aegis/sentinel.py` | **Pillar 6:** Standalone Out-of-Band Watchdog monitoring heartbeats & enforcing emergency flatten |
| `aegis/telemetry.py` | **Pillar 7:** Multi-horizon markouts (`+1s` to `Exit`) + automated `0.0x` Shadow Quarantine allocator |
| `aegis/backtester.py` | Out-of-sample Walk-Forward Lab comparing **AEGIS-QUANT vs. Original RSI Taker Bot** on real historical candles |
| `ui/index.html` | Real-time institutional trading & telemetry web cockpit (`http://0.0.0.0:8080`) |

---

## Quick Start Commands

```bash
# 1. Run all unit & architecture verification tests
pytest -v

# 2. Run the Walk-Forward Strategy Lab (AEGIS-QUANT vs. Naive RSI Taker Bot on real Binance data)
python3 run_backtest.py

# 3. Start the Live Quant Engine + Sentinel Watchdog + Web Cockpit (Port 8080)
python3 run_cockpit.py
```

---

## Production AWS Tokyo (`ap-northeast-1`) Go-Live Checklist

1. Deploy on Ubuntu 24.04 in **AWS `ap-northeast-1` (Tokyo)** (~1.2–2.8ms RTT to Binance & Bybit matching engines).
2. Create **two separate API keys** per exchange (**NEVER** enable Withdrawal permissions):
   - Primary Key: `Spot & Margin / Derivatives Orders`
   - Sentinel Key: `Read + Cancel + Reduce-Only Close ONLY`
3. Start for **2–4 weeks in `PAPER_LIVE`**, inspect your `+5s` Markout curve in **Tab 3**, then test min-notional orders (`$50–$100`, `1x` leverage) before scaling capital.
