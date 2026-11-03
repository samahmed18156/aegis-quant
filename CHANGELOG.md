# Changelog

All notable changes to AEGIS-QUANT.

---

## [3.0.9] — 2026-11-03

**Theme: a missing env var must never take the site down.**

The v3.0.8 deploy failed on Render:

```
Set AEGIS_PIN in your environment, or use AEGIS_HOST=127.0.0.1 for local-only access.
==> No open ports detected, continuing to scan...
==> Exited with status 1
```

### Split verdict

- **The trigger was environmental (yours).** `AEGIS_PIN` was absent from the Render
  environment. Render also deletes dashboard env vars that are not declared in
  `render.yaml`, which is one way it can vanish when other vars are edited.
- **The failure mode was ours.** Three separate places aborted the process when the
  PIN was missing or weak:

  | Location | Behaviour |
  |---|---|
  | `SecurityConfig._validate_pin` | raised `ValueError` at config load |
  | `run_cockpit._build_config` | `SystemExit` |
  | `create_web_app.on_startup` | `RuntimeError` |

  That is wrong by design. The requirement is *public live viewing, PIN-locked
  controls*. Every control handler already calls `check_pin_or_reject`, and
  `verify_pin()` returns `False` when no PIN is configured, so the controls were
  already safe. Aborting bought nothing and cost everything: Render reported
  "No open ports detected" — a message that points at port binding and hides the
  real cause — and the dashboard went dark over an env-var typo.

### Fixed

- **PIN validation never raises.** A bad PIN sets `pin_status()` to `MISSING` or
  `WEAK` instead of crashing. `pin_problem()` returns a human reason.
- **Read-only lockdown.** A public bind with no usable PIN now boots normally:
  dashboard `200`, `/api/health` `200`, `/api/state` `200`, and **every** control
  endpoint `401 INVALID_OPERATOR_PIN`.
- **A weak PIN can never authenticate.** `verify_pin()` refuses any PIN whose
  `pin_status()` is not `OK`, so `AEGIS_PIN=abcdefgh` locks the controls rather
  than silently becoming a valid credential.
- **Visible on both surfaces.** `/api/health` gains `controls`, `pin_status` and
  `lockdown`; `/api/state` gains a `security` block; the cockpit shows a red
  READ-ONLY MODE banner naming the exact problem.
- **`render.yaml` declares the Upstash vars** with `sync: false`, so a Blueprint
  sync cannot delete them the way it may have deleted `AEGIS_PIN`.

### Verified

Simulated the exact Render failure — `AEGIS_HOST=0.0.0.0`, `PORT=10000`, no PIN:

```
host=0.0.0.0  pin_status=MISSING  controls=False
/api/health          -> 200
/ (dashboard)        -> 200   served
/api/state           -> 200   served
POST flatten w/ PIN  -> 401   INVALID_OPERATOR_PIN
POST flatten no PIN  -> 401   INVALID_OPERATOR_PIN
POST set capital     -> 401   INVALID_OPERATOR_PIN
POST auth verify     -> 401   INVALID_PIN
equity unchanged
```

97 tests passing, including five new invariants: PIN validation never raises, a
weak PIN cannot unlock controls, a missing PIN reports read-only lockdown, app
startup never raises without a PIN, and a local bind is not treated as lockdown.

---

## [3.0.8] — 2026-10-25

**Theme: a paper run that cannot survive a restart cannot be a two-week test.**

Checked the live v3.0.7 deployment. It was working correctly — 36 minutes in it had
built a real track record for the first time:

```
shadow_eq $149.97 (-0.019%)   realized -$0.0979
W/L 1/3 (25%)   PF 0.267   maxDD 0.073%
real account $150.00   fees $0.00
ADAUSDT   -$0.00  (-1.0bps)  TIME_REBALANCE
UNIUSDT   -$0.05 (-26.9bps)  TIME_REBALANCE
AAVEUSDT  -$0.08 (-37.5bps)  TIME_REBALANCE
APTUSDT   +$0.04 (+17.9bps)  TIME_REBALANCE
```

Then the service restarted and **all of it vanished**: `closed=0`, `realized=$0.00`,
0 curve points. Render's free tier wipes local disk on restart. A two-week paper
test would have restarted from zero every time Render recycled the container.

### What was already there (and dormant)

Cloud persistence existed — `save_cloud_checkpoint` / `load_cloud_checkpoint_on_boot`
against Upstash Redis — but no credentials were configured, so it silently fell back
to the ephemeral disk.

### Fixed

- **The shadow track record is now in the persisted bundle**: shadow realized P&L,
  win/loss counts, gross profit/loss, the equity curve, high-water mark and max
  drawdown. Previously only the real ledger survived a checkpoint, so a shadow-only
  run lost everything.
- **Cloud saves are rate-limited separately from disk saves.** Disk writes every
  20 s (free); cloud upload every 5 min (protects Upstash's 10k commands/day and
  Render's 5 GB/month egress).
- **`/api/state` now reports persistence honestly:**

  ```json
  "persistence": { "cloud_redis_enabled": false, "survives_restart": false,
                   "checkpoint_bytes": 100522 }
  ```

  `survives_restart: false` means the operator is being told the truth before
  wasting two weeks.

### Measured

Checkpoint with a realistic book (120 equity points, 1,200 shadow points, 4 open
positions, 150 closed trades): **100.5 KB**.

| Resource | Usage | Free allowance | Headroom |
|---|---|---|---|
| Render egress | 848 MB/month | 5,000 MB | 83% |
| Upstash commands | 288/day | 10,000/day | 97% |
| Upstash storage | 100 KB | 256 MB | ~99.96% |

92 tests passing, including four new invariants: the shadow record is exported, it
is restored, the cockpit states whether state survives a restart, and cloud saves
can be deferred.

### Action required by the operator

A free Upstash Redis database, then two environment variables in Render:

```
UPSTASH_REDIS_REST_URL    = https://xxx.upstash.io
UPSTASH_REDIS_REST_TOKEN  = <token>
```

Until those are set, `/api/state` will keep reporting `survives_restart: false`
and every restart resets the paper run.

---

## [3.0.7] — 2026-10-25

**Theme: the leverage ceiling was invisible in the only mode that runs.**

Checked the live v3.0.6 deployment 13 minutes in: shadow ledger recording
correctly (`shadow_equity_usd` 150.00 → 150.08, 11 curve points, max DD 0.027%),
real account untouched (`$150.00`, `$0.00` realized, `$0.00` fees, zero real
orders). Execution healthy: 23 signals, 4 fills, 0 toxic cancels.

But two legs were showing **19.9%** and **19.3%** of equity against an 18% per-leg
cap. Investigating that turned up a deeper problem.

### Root cause (ours)

`compute_portfolio_exposures` splits the book into live and shadow slices and
returns `gross_notional_usd` for the **live slice only**:

```python
live_positions = [p for p in positions.values() if not p.shadow]
gross_usd = sum(p.notional_usd for p in live_positions)
```

The risk firewall then caps new orders at
`eq * max_account_leverage - exp["gross_notional_usd"] - resting`.

On a shadow-only deployment the live slice is **always empty**, so that expression
evaluated to `eq * 1.5 - 0 - 0` on every single evaluation. The 1.5x gross-leverage
ceiling never bound. The shadow book could have grown without limit while the risk
engine reported it was inside a cap.

The two oversized legs were hedge legs, not breaches: hedges are beta-scaled
(`beta_ratio` 0.40–2.20x) to neutralise the pair, so a hedge on a low-beta primary
is legitimately larger than the primary. That behaviour is correct and unchanged.

### Fixed

- **`total_gross_notional_usd` added to the exposure report** — live + shadow gross
  across the whole book.
- **The leverage firewall now judges against the book the order will join.** A
  shadow order consumes the shadow slice; a live order consumes the live slice.
- **`resting_notional_usd` counts ENTRY notional across the whole book.** It
  previously excluded shadow orders, so pending shadow orders stacked past the
  ceiling too.
- **Hedge legs respect the same ceiling.** They were posted directly with no
  leverage check at all. Now they are clamped to remaining headroom, and if less
  than $8 of headroom remains the primary is flattened rather than left naked
  (`HEDGE_LEVERAGE_CEILING`).

### Verified

Two independent limits now protect the book:

```
S0USDT  approved  $20.00  gross_before $0.00   (0.00x)
S1USDT  approved  $20.00  gross_before $20.00  (0.13x)
S2USDT  approved  $20.00  gross_before $40.00  (0.27x)
S3USDT  approved  $20.00  gross_before $60.00  (0.40x)
S4USDT  VETOED    $0.00   gross_before $80.00  (0.53x)  MAX_PAIRS_ACTIVE (2/2)
```

Exposure now reports truthfully: a shadow book holding $400 gross against $150
equity reports **2.67x**, where the old code reported 0.00x.

88 tests passing, including three new invariants: the exposure report sees shadow
gross, the leverage ceiling sees the shadow book, and the hedge clamp is present in
the posting path.

---

## [3.0.6] — 2026-10-25

**Theme: the paper run is now measurable.**

First full check of the live v3.0.5 deployment (5.4 h uptime, 1,484 msg/s,
55.7M events, 20 coins, both venues direct):

```
signals=30  routed=54  fills=52  toxic_cancels=0
open=4  closed=25
equity=$150.00   pnl=$+0.0000 (+0.000%)
```

Everything executed correctly — and the account never moved. 25 closed trades
carrying `pnl_bps` from -92.8 to +43.2 had produced exactly zero change in equity.

### Root cause (ours)

`_close_position` computed the P&L correctly and then discarded it:

```python
if not pos.shadow:
    self.fees_paid_usd += exit_fee
    self.realized_pnl_usd += net_leg_pnl
```

`realized_pnl_usd` is only accumulated for **real** positions. The operator is
required to run shadow-only (the model is untrained, AUC 0.4967), so on the only
configuration actually deployed, **no trade ever touched the account**. A two-week
paper test would have produced a list of trades and no result: no equity curve, no
drawdown, no win rate, no profit factor, and position sizing that never adapts.

### Fixed

- **Shadow trades book to their own ledger** — `shadow_realized_pnl_usd`, plus
  `shadow_wins/losses` and gross profit/loss. The real ledger stays untouched
  (shadow fills still pay no real fees and place no real orders).
- **Shadow equity curve.** `shadow_equity_usd` = initial + booked shadow P&L + open
  shadow P&L, sampled every 60 s into `shadow_equity_curve`.
- **Shadow statistics in the cockpit**: `shadow_net_pnl_pct`, `shadow_win_rate_pct`,
  `shadow_profit_factor`, `shadow_max_drawdown_pct`, and a KPI card showing all four.
- **Survives checkpoint/restore**, so `/api/state/backup` no longer loses the paper
  track record.
- **Entry notional is exposed separately** (`entry_notional_usd`) because
  `notional_usd` is mark-to-market and drifts. Cap compliance is judged at entry; a
  leg showing 22.3% of equity was a $27 entry that had appreciated, not a breach.

### Verified

Five-step simulated sequence — win, win, loss, larger loss, small win:

```
                    real_eq  shadow_eq  pnl     %      W L  win%  PF    dd%
start               150.00   150.00     0.00   0.000   0 0   0.0   —     0.00
SOLUSDT LONG        150.00   150.52    +0.52  +0.35    1 0 100.0   —     0.00
ETHUSDT SHORT       150.00   150.71    +0.71  +0.48    2 0 100.0   —     0.00
AVAXUSDT LONG       150.00   149.89    -0.11  -0.07    2 1  66.7  0.87  0.55
NEARUSDT SHORT      150.00   149.28    -0.72  -0.48    2 2  50.0  0.50  0.95
SUIUSDT LONG        150.00   150.07    +0.07  +0.05    3 2  60.0  1.05  0.95
```

Real equity unchanged throughout — shadow results never contaminate the real ledger.

85 tests passing, including five new invariants: shadow closes book to the shadow
ledger, losses book too, the ledger survives a checkpoint roundtrip, the cockpit
exposes all shadow statistics, and positions expose entry notional for cap checking.

---

## [3.0.5] — 2026-10-25

**Theme: the paper fill model was measuring noise, not the market.**

v3.0.4 went live cleanly (`coins=20`, 840 msg/s, both venues direct). But over six
minutes the cockpit booked **6 signals, 0 fills, 6 cancels** — every order killed
by the toxic-flow shield. My local reproduction was filling fine, which was the clue:
this sandbox is geo-blocked and falls back to slow kline data, so the book barely
churns. Render has a live 840 msg/s book.

### Root cause (ours)

The shield cancelled any maker order when *displayed* top-of-book size fell 65%:

```python
depletion = 1.0 - (curr_top_qty / order.initial_top_qty)
if depletion >= 0.65 and adverse_skew:
    cancel("QUEUE_DEPLETION (%d%% vanished)")
```

Two things are wrong with that.

1. **Displayed level size is not a queue.** On a live feed it churns constantly as
   orders arrive and cancel. Comparing a snapshot from post time against the current
   snapshot across different price levels measures noise.
2. **A shrinking queue ahead of us is favourable.** We advanced in line. Cancelling
   because the queue got shorter is exactly backwards.

Isolated proof, identical price path in every case, only level-size behaviour changed:

| Top-of-book behaviour | Fill rate | Toxic cancels |
|---|---|---|
| Constant level size | **49.4%** | 0 |
| Realistic churn, 200 msg/s | 15.9% | 97 |
| Realistic churn, 800 msg/s | **5.1%** | 111 |

The model's fill rate was being set by level-size noise, not by price action.

### Fixed

- **Queue consumption now uses real traded volume.** `MarketStateSlot` gained
  monotonic `bid_trade_usd` / `ask_trade_usd` counters, incremented on every
  aggressor print across all three ingest paths (Binance `aggTrade`, Bybit
  `publicTrade`, Bybit `trades`). The EMS differences two ticks to get exactly the
  volume that executed on our side.
- **Queue modelled in USD, not contracts**, so a repriced level no longer corrupts
  the arithmetic.
- **The depletion cancel is gone.** `QUEUE_DEPLETION` no longer exists; a test now
  fails if it returns. `toxic_queue_depletion_ratio` is documented as deprecated.
- **Honest degraded mode.** If a feed carries no trade prints (geo-fallback), queue
  consumption is unobservable, so the engine falls back to requiring the market to
  trade *through* our limit — strictly harder than the full model. It never silently
  stops filling.
- Genuine toxicity detection is unchanged: BTC lead impulse (±10 bps) and microprice
  flip (±3.2 bps) still cancel.

### Verified

- Reproduction harness: fills **9 → 97**, toxic cancels **111 → 0** on the same book.
- Live end-to-end on a $150 account: 2 fills, $20 legs, 0 toxic misfires.
- 80 tests passing, including six new queue-model invariants: size churn never
  cancels, size churn alone never advances the queue, real volume does, wrong-side
  volume does not, no fill while the market is away, and `QUEUE_DEPLETION` cannot
  reappear in the source.

---

## [3.0.4] — 2026-10-24

**Theme: paper results must describe the account you will actually trade.**

v3.0.3 fixed the silent boot failure and the live site came up healthy
(`coins=20`, `ws=True`, `1470 msg/s`, 4 shadow positions, `-0.0%` net beta).
Auditing that live snapshot exposed a sizing flaw that would have invalidated
every paper result.

### Fixed

- **CRITICAL — shadow orders ignored the position cap.** The shadow branch
  returned early with `max(target_notional, 100.0)` — a hardcoded **$100 floor**
  applied after the equity-capped size had already been computed. On a $150
  account, one leg would have been **$100 = 67% of equity**. Paper trading would
  have measured a fantasy account, not the real one.
- **Shadow now passes the full leverage and beta firewall.** It previously
  skipped both, so shadow legs were systematically larger than real ones.
  Shadow and real now produce identical notionals for identical inputs.
- **The beta firewall made new pairs impossible.** v3.0's fix (1.5) required a
  *confirmed filled* hedge before granting any beta credit. But a pair's first leg
  always arrives unconfirmed, so at $400 every pair was vetoed by its own
  firewall (`+21.6% > ±12%`) and nothing could ever open again.

### Changed — graded beta exposure

| Hedge state | Beta used | Rationale |
|---|---|---|
| No hedge declared | `1.00 × beta` | genuinely naked directional risk |
| Declared, not filled | `0.35 × beta` | bounded legging risk |
| Confirmed (both legs) | `0.05 × beta` | genuinely neutral |

This keeps fix 1.5 honest (no fantasy 5% for unfilled hedges) while allowing new
pairs to open. Verified: naked leg at $400 is **vetoed**; the same leg declared
as a pair is **approved at $72**.

### Verified

- Shadow sizing by equity: $150 → $20 (13%), $400 → $72 (18%), $1,000 → $120 (12%).
  Previously $150 → $100 (67%).
- 73 tests passing, including three new invariants: shadow never exceeds the
  position cap, shadow and real sizing agree, and a hedged pair survives the beta
  cap that vetoes an equivalent naked leg.

---

## [3.0.3] — 2026-10-24

**Theme: a silent boot death is worse than a crash.**

The v3.0.2 deploy succeeded and the service reported **LIVE**, but it served
`coins: 0`, `venue_status: {}`, `events_ingested: 0`. The cockpit looked healthy
while doing absolutely nothing.

### Root cause

`probe_connectivity()` in both connectors ended with an **unprotected
`raise_for_status()`** on its geo-fallback path:

```python
async with s.get(f"{self.VISION_API}/api/v3/time") as resp:
    resp.raise_for_status()      # <-- no try/except
```

When both Binance and Bybit direct endpoints are geo-blocked, the fallback is the
only path left. If it also fails, the exception propagates through `asyncio.gather`
out of `sensory.start()`, and the background boot task dies. `on_startup` uses
`create_task`, so **nothing ever awaited it** — the exception vanished.

Result: HTTP server up, no market data, no error visible anywhere.

### Fixed

- **Venue probes can no longer raise.** Both connectors now catch every failure and
  return an explicit `BINANCE_UNREACHABLE` / `BYBIT_UNREACHABLE` status with the
  underlying error, instead of throwing.
- **Boot is now supervised.** `_boot_sensory_supervised()` retries up to 12 times
  with backoff (5s → 60s), tears down partial state between attempts, and journals
  `BOOT_STAGE_FAILED` / `BOOT_FAILED` with the traceback.
- **Boot state is visible.** `/api/state` reports `boot.stage`, `boot.attempts`,
  `boot.error`, `boot.trace_tail` and `boot.venues`. `/api/health` reports
  `boot_ok`, `boot` stage and `boot_error`, so an uptime monitor can alert on a
  half-dead service.
- Failure to discover any symbols now raises a descriptive error rather than
  silently returning an empty universe.

### Verified

- **Network fully blocked** (every HTTP call patched to raise): boot survives,
  retries, and still reaches `SENSORY_READY` via the scanner's static fallback.
- **Normal operation** (both venues geo-blocked, exactly like Render Singapore):
  `coins=20`, `ws=True`, `300-440 msg/s`, `boot_ok=True`, `attempts=1`.
- 65 tests passing.

---

## [3.0.2] — 2026-10-24

**Theme: the code was right, the binding was wrong.**

Deploying v3.0.1 to Render failed the platform health check:

```
==> No open ports detected on 0.0.0.0, continuing to scan...
==> Port scan timeout reached. Detected open ports on localhost
    -- did you mean to bind one of these to 0.0.0.0?
```

The app started perfectly — but bound `127.0.0.1`. A container's reverse proxy
cannot reach loopback, so the service was unreachable while looking healthy.

### Fixed

- **CRITICAL — PaaS bind detection was too narrow.** v3.0.1 only checked a literal
  `RENDER` environment variable. On the real Render service that variable was not
  present, so the safe `127.0.0.1` default was chosen. Detection now uses
  independent signals: 18 platform markers (Render, Fly, Railway, Heroku, Kinsta,
  Azure, AWS), container filesystem markers (`/.dockerenv`, `/run/.containerenv`),
  and the platform `PORT` convention.
- **Boot is now never silent about binding.** Every start logs
  `bind=<host>:<port> paas_detected=<bool> AEGIS_HOST=<value> PORT=<value>`.
  If a container platform is detected but a loopback bind was selected, a loud
  warning explains the consequence and the fix.
- `render.yaml` sets `AEGIS_HOST=0.0.0.0` explicitly, so a Blueprint deploy cannot
  depend on auto-detection at all.

### Added

- 11 regression tests pinning every PaaS signal and confirming local use still
  binds loopback. (62 tests total.)
- Verified end-to-end in a container-like environment: the process listens on
  `0.0.0.0:10000` and `/api/health` returns `200` when called from a **non-loopback**
  container address — exactly how Render's proxy reaches it.

---

## [3.0.1] — 2026-10-24

**Theme: the training result was correct — and that exposed a dangerous gate.**

The first real training run returned **CV AUC 0.4967** (coin flip) on 6 months of
15m klines. Replication confirmed it exactly (0.4920) with clean shuffled-label
controls (0.50). The features genuinely have no predictive power at this horizon.
That is a valid scientific result, not a bug.

But it revealed a critical flaw: **a zero-edge model could still approve trades.**

### Fixed

- **CRITICAL — low-AUC models are now refused.** A model trained on a 63%-positive
  label set outputs ~0.63 probability regardless of skill. That sails straight
  through the `0.60` meta gate. New `MIN_ACCEPTABLE_AUC = 0.52`: any model below it
  is reported as `UNTRAINED_LOW_AUC` and forced to shadow-only, with an
  uninformative 0.50 probability so it cannot pass the gate.
- `test_onnx_meta_labeler_calibration_and_latency` was environment-dependent: it
  passed before training and failed afterwards because the engine correctly loaded
  the new ONNX. Now uses an isolated `tmp_path`.
- `train_meta.py` parsed the **wrong kline column** for taker-buy flow (`r[6]`,
  which is close_time, instead of `r[9]`, taker buy base volume). Order-flow
  features were therefore never real. Old caches are now explicitly rejected with
  instructions to re-download.
- `preflight.py` false alarms: `/api/config/keys -> 401` was labelled "good, gone"
  (it means the endpoint still exists on v2.9), and a missing `training_state`
  field on v2.9 was reported OK. Both now report accurately.

### Added

- `deploy.bat` — double-clickable Windows deploy that bypasses the PowerShell
  execution policy for one run only. `push_cloud.ps1` was blocked by
  `UnauthorizedAccess` on a default Windows 10 policy.
- AUC quality gate surfaced in the cockpit banner, `/api/state`, and preflight.
- Regression tests for the gate (51 tests total).

### Verified negative results (documented, not hidden)

| Feature set | CV AUC | Verdict |
|---|---|---|
| Price-only (v3.0 baseline) | 0.4920 | no edge |
| + real taker-flow + cross-sectional rank | 0.4973 | no edge |
| Pair-spread target (market-neutral) | 0.5017 | no edge |
| Shuffled-label control | 0.5000 | pipeline clean |

Conclusion: OHLCV-derived features do not predict a 45 bps / 12-bar triple barrier
on 15m crypto. **Do not trade this model.** Collect real L2 microstructure with
`AEGIS_RECORD_DATA=1` and retrain before reconsidering.

---

## [3.0.0] — 2026-10-24

**Theme: honesty over hype.**

v2.9 was down -0.86% after 18 hours of live paper trading. Investigation showed the
loss was not the main problem — the main problem was that **nobody could tell whether
the edge was real**, because the meta-labeler was trained on a hand-written formula,
the backtester used next-bar data, and paper mode filled hedge legs instantly for free.
v3.0 makes the system measurable and fail-closed.

### Added

**Labeling & training**
- `aegis/labeling.py` — triple-barrier labels (target / stop / time) from real price paths.
  Same-bar target+stop collisions resolve pessimistically to STOP.
- `train_meta.py` — offline trainer: paged kline downloads, purged k-fold CV with embargo,
  isotonic calibration, AUC/Brier/reliability/feature-importance reporting, ONNX + JSON export.
- `aegis/stats.py` — bootstrap CIs, probabilistic & deflated Sharpe, purged k-fold splitter,
  cost sensitivity, random-entry control, significance verdict.
- `aegis/monitor.py` — CUSUM drift monitor, market data recorder, expectancy calculator.

**Edge estimation**
- `EdgeEstimate` — empirical forward-return table per (pod, regime, side) with a shrunk
  lower confidence bound. Sizing uses the **lower bound**; zero/negative edge means no real trade.

**Risk**
- Fail-closed model gate: `UNTRAINED`/stale model → shadow-only, hard-enforced at the risk firewall.
- Friction gate now includes taker stop-exit cost and an adverse-selection slippage haircut.
- Beta firewall uses **real confirmed positions** (both legs filled), not an assumed 5%.

**Execution**
- Hedge-leg state machine: `post-only → taker/IOC fallback → flatten primary`.
  Primary unwinds at taker prices if a hedge cannot be established.
- Hedge orders **actually dispatched to the exchange** in `TESTNET`/`MAINNET` (previously absent).
- Paper fills require latency (350 ms) **and** price penetration (0.4 bps); touch-alone no longer fills.
- Cost model calibrated from observed fills, surfaced in the cockpit.

**Observability**
- Cockpit shows training state (`UNTRAINED` / stale warnings), CUSUM drift per pod,
  hedge-leg states, execution quality, and an expectancy simulator with micro-account warnings.

**Security**
- Public bind refuses to start without a strong PIN (≥8 chars, letter + digit, no common defaults).
- CORS restricted to same-origin or explicit allowlist; security headers on every response.
- PIN rate limiting and lockout; global per-IP request limiter.
- `/api/config/keys` removed. Credentials come from environment variables only.

### Fixed

- **1.1** `brain.classify_regimes` reused the last slot's `hurst`/`vol_z` for every symbol.
  Now each slot is classified from its own stats.
- **1.2** Backtester toxic-flow filter used the **full next-bar BTC open→close** (lookahead).
  Now uses only completed-bar information available at entry.
- **1.3** Backtester silently generated random-walk data when the download failed and cached
  it as real. Now raises `BACKTEST_DATA_UNAVAILABLE`; only real data is ever cached.
- **1.4** Live hedge leg was never sent to the exchange. Now dispatched, with fallbacks.
- **1.5** Beta firewall assumed 5% beta for "hedged" pairs. Now requires two confirmed legs.
- **1.6** Friction gate ignored stop-exit cost and slippage. Now includes both.
- **1.7** `pickle.load` removed. Model is ONNX + JSON metadata only.
- **1.8** Version strings unified at `3.0`; README rewritten without "institutional-grade"
  or "0.00% beta" claims.
- **9.1** *(found during deploy prep)* pydantic v2 does not validate `default_factory` values,
  so an env-supplied `AEGIS_PIN=abcdefgh` (8 letters, no digit) would have been accepted on a
  PUBLIC bind. Added `validate_default=True` plus an `EngineConfig` validator that mirrors the
  `SecurityConfig` rules. Regression tests added.

### Changed

- Cloud platforms (Render / Fly / Railway / Heroku) are auto-detected and bind `0.0.0.0`
  automatically, so a localhost-first default cannot break a PaaS deploy health check.
- `MetaLabelerEngine` no longer trains synthetically at boot. It loads a model or reports `UNTRAINED`.
- Default bind changed from `0.0.0.0` to `127.0.0.1`.
- Empty `AEGIS_PIN` now means **controls locked**, not "controls open".
- Emergency flatten also cancels in-flight hedge legs.
- Checkpoints persist hedge legs and the calibrated cost model.

### Removed

- Synthetic meta-labeler dataset generator.
- `meta_labeler_fallback.pkl` and all pickle usage.
- `/api/config/keys` endpoint.
- Random-walk backtest fallback.
- Marketing claims that the code could not substantiate.

### Deployment tooling (new)

- `preflight.py` — local + post-deploy verification: file presence, security patterns,
  PIN strength, bind resolution, model state, test suite, live health, PIN lockdown,
  and removal of the credentials endpoint.
- `DEPLOY_NOW.ps1` — one-command Windows deploy with PIN validation and live verification.
- `DEPLOY.md` — step-by-step Render guide including rollback and troubleshooting.

### Migration from v2.9

1. Your `models/meta_labeler_fallback.pkl` is ignored — delete it.
2. Run `python train_meta.py --months 6`. Without it, the bot is shadow-only.
3. Set `AEGIS_PIN` before any public deployment, or the app will refuse to start.
4. Re-run `python run_backtest.py`; old numbers are not comparable (they contained lookahead).

### Known limitations

- Trained on OHLCV only: 7 of 12 features are neutral constants at training time.
  Use `AEGIS_RECORD_DATA=1` to collect real microstructure, then retrain.
- No profit guarantee. Backtests are hypotheses and can be invalidated by regime change.

---

## [2.9.0] — previous

Removed hedge-leg `*0.5` halving, raised `min_exchange_floor` to $20 for sub-$400 equity,
raised `max_single_position_pct` to 0.18, beta-weighted hedge floor of $8.

## [2.8.0]

Exact micro-account beta neutrality; higher-beta-first primary leg ordering.

## [2.7.0]

1-Click $150 Real Micro Mode.
