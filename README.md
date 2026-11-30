# AEGIS-QUANT v3.0.9

**A crypto perp trading system that is honest about what it does and does not know.**

> v3.0 exists because v2.9 was losing money and nobody could tell why.
> The answer was uncomfortable: the "AI" meta-labeler was trained on a hand-written
> formula, the backtest peeked at future prices, and paper mode filled hedge legs
> for free. This release removes all three.

---

## What v3.0 changes

### It fails closed
No real-trained model → `backend = "UNTRAINED"` → every signal is **shadow-only**.
No real orders. No exceptions. The dashboard shows a red banner telling you why.

### The meta-labeler learns from real prices
- Labels come from **triple-barrier** outcomes on real klines (target / stop / time).
- Training is offline via `train_meta.py` (needs internet) with **purged k-fold CV + embargo**.
- Probabilities are **isotonic-calibrated**; you get AUC, Brier, a reliability curve, and feature importance.
- Model output is **ONNX + JSON metadata**. `pickle` is gone — it was both unsafe and a cross-OS liability.

### The backtest cannot lie to itself
- No synthetic random-walk fallback. If the download fails, it **raises**.
- No lookahead in the toxic-flow filter (it used next-bar BTC data).
- Passive fills require **price penetration**, not a touch, plus an adverse-selection haircut.
- Reports **bootstrap CI, deflated Sharpe, cost sensitivity (1x/2x/3x), a random-entry control**, and an automatic **`NOT STATISTICALLY SIGNIFICANT`** flag.

### Execution is modelled like a real venue
- The hedge leg does **not** fill for free. It runs a state machine:
  `primary filled → post-only hedge (5s) → taker/IOC fallback → flatten the primary if still unhedged`.
- In `TESTNET`/`MAINNET` the hedge order is **actually sent to the exchange** (it previously was not).
- Paper fills require latency + penetration, so paper results stop overstating quality.

### Security is no longer a suggestion
- Binds `127.0.0.1` by default. A public `0.0.0.0` bind **refuses to start** without a strong PIN.
- PIN rules: ≥8 chars, must contain a letter and a digit, common defaults rejected.
- CORS locked to same-origin or an explicit allowlist. API rate limiting uses the direct peer address (client-supplied `X-Forwarded-For` is ignored); PIN lockout is isolated per peer so one client cannot lock out every operator. Rate-limit buckets have a bounded client table. Security headers.
- **`/api/config/keys` removed.** Credentials come from environment variables only.

---

## Architecture

| Pillar | Module | Responsibility |
|---|---|---|
| 1 Sensory | `aegis/sensory.py` | Binance + Bybit WS/REST, Top-20 scanner, Bybit kline warmup |
| 2 State | `aegis/journal.py` | Conflating memory ring, CRC32 event journal, SQLite fills |
| 3 Alpha | `aegis/brain.py` | Regime classifier, 3 pods, ONNX meta-labeler, empirical edge |
| 4 Risk | `aegis/risk.py` | Beta firewall, friction gate, drawdown throttle, fail-closed gate |
| 5 Execution | `aegis/ems.py` | Maker pegging, toxic-flow shield, hedge state machine, cost calibration |
| 6 Sentinel | `aegis/sentinel.py` | Out-of-band kill switch, deadman DCP |
| 7 Telemetry | `aegis/telemetry.py`, `aegis/monitor.py` | Markouts, CUSUM drift, expectancy, data recorder |

**New in v3.0:** `aegis/labeling.py`, `aegis/stats.py`, `aegis/monitor.py`, `train_meta.py`, `compare_paper_vs_testnet.py`.

---

## Quick start

```bash
pip install -r requirements.txt

# 1. Train on real data (needs internet) — REQUIRED before any real trading
python train_meta.py --months 6

# 2. Backtest honestly
python run_backtest.py

# 3. Paper trade
python run_cockpit.py        # http://127.0.0.1:8080
```

If you skip step 1, the bot runs **shadow-only**. That is deliberate.

---

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `AEGIS_MODE` | `PAPER_LIVE` | `PAPER_LIVE` \| `TESTNET` \| `MAINNET` |
| `AEGIS_HOST` | auto | `127.0.0.1` locally; `0.0.0.0` on PaaS/containers. Public bind requires a strong `AEGIS_PIN` |
| `AEGIS_PIN` | *(empty)* | ≥8 chars, letter + digit required for public bind |
| `AEGIS_CORS_ORIGINS` | *(empty)* | Comma-separated allowlist |
| `AEGIS_INITIAL_EQUITY` | `10000` | Paper starting balance |
| `AEGIS_RECORD_DATA` | `0` | `1` records real L2/trade snapshots for future training |
| `BINANCE_API_KEY/SECRET` | *(empty)* | Environment only — no UI endpoint |
| `BYBIT_API_KEY/SECRET` | *(empty)* | Environment only |

---

## Deployment (Render free tier)

This repository includes `render.yaml` as a Render Blueprint with `autoDeploy: true`.
Once the Blueprint is connected to this GitHub repository and its production branch, each new commit to that branch triggers a Render deployment. The app needs a persistent always-on Python process for its WebSockets and background workers; Render is a better fit than Vercel's request-oriented/serverless model.

```yaml
services:
  - type: web
    name: aegis-quant
    runtime: python
    region: singapore
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: python run_cockpit.py
    envVars:
      - key: AEGIS_HOST
        value: 0.0.0.0            # required by Render
      - key: AEGIS_PIN
        generateValue: false      # SET THIS YOURSELF: 12+ random chars
      - key: AEGIS_MODE
        value: PAPER_LIVE
```

**Before you deploy:**
1. Set `AEGIS_PIN` to a long random string. Without it the container **will not start** (that is the point).
2. Keep `AEGIS_MODE=PAPER_LIVE`. `MAINNET` requires a trained model *and* a passing backtest.
3. Add an UptimeRobot 5-minute ping to `/api/health` to stop free-tier spin-down.
4. Free tier has ephemeral disk — state is restored from the checkpoint; a restart loses recordings.

---

## Measured result (read this)

Trained on 6 months of real 15m klines across 8-10 majors:

| Feature set | CV AUC | Verdict |
|---|---|---|
| Price-only | **0.4920** | no edge |
| + real taker flow + cross-sectional rank | **0.4973** | no edge |
| Pair-spread (market-neutral target) | **0.5017** | no edge |
| Shuffled-label control | **0.5000** | pipeline verified clean |

**The model has no predictive power on OHLCV data at this horizon.** The engine
therefore refuses it: `MIN_ACCEPTABLE_AUC = 0.52` forces `UNTRAINED_LOW_AUC` and
shadow-only. This is the system working correctly.

What to do next: collect real L2/trade microstructure with `AEGIS_RECORD_DATA=1`,
then retrain. Do not trade real money on the current model.

---

## Honest limitations

These are real and are not going away:

- **Klines are not order-book data.** `train_meta.py` trains on OHLCV, so 7 of the 12 features are neutral constants. Live microstructure features are only populated at runtime. Record them with `AEGIS_RECORD_DATA=1` and retrain later for a genuinely better model.
- **A backtest is a hypothesis, not a forecast.** Regime change, fee changes, and latency all invalidate it.
- **$150 is a micro account.** Exchange minimum notionals and fixed fees dominate. The expectancy calculator in the UI will tell you when the math is hopeless — believe it.
- **No profit guarantee.** v3.0 makes the system *measurable*. It does not make it *profitable*. Anyone who tells you otherwise is selling something.

---

## Deploying

See **[DEPLOY.md](DEPLOY.md)** for the full Render walkthrough, including the
PIN requirement that will stop the service from booting if it is weak.

Quick version:
```bash
python preflight.py --pin "YourPin123"       # local checks
./push_cloud.ps1                              # push -> Render auto-deploys
python preflight.py --url https://your-app.onrender.com --pin "YourPin123"
```

---

## Tests

```bash
python -m pytest tests/ -v
```

44 tests covering: per-slot regime classification, no-lookahead, fail-closed UNTRAINED, triple-barrier labeling, purge/embargo, deflated Sharpe, CUSUM drift, hedge state machine, beta firewall on real positions, security defaults, and version consistency.

---

## License

Private / personal use. No warranty. Trading loses money. Size accordingly.
