# AEGIS-QUANT v3.0 — RUNBOOK

**The only path to real money. Follow it in order. Do not skip steps.**

```
train_meta.py  →  run_backtest.py  →  paper trade (weeks)  →  compare vs testnet  →  real
```

---

## Step 0 — Install

```powershell
cd AEGIS-QUANT-v3.0
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Step 1 — Train the model (needs internet, ~10–20 min)

```powershell
python train_meta.py --months 6
```

Expected output:
```
[3/6] Purged k-fold CV (5 folds, embargo 6 bars)
  fold 1: n_train= 4211 n_test= 1053  AUC=0.54xx  Brier=0.24xx
  ...
  MEAN AUC = 0.5xxx
  MEAN Brier = 0.24xx
  saved models/meta_labeler.onnx
  saved models/meta_labeler_meta.json
```

**How to read it:**
- `AUC ≈ 0.50` → the model has **no edge**. It will still run, but the meta gate will filter almost everything. That is correct behaviour.
- `AUC 0.54–0.58` → modest but usable signal.
- `AUC > 0.62` on real OHLCV → verify there is no leakage before believing it.

Save the fold table. You will compare live results against it.

---

## Step 2 — Backtest honestly

```powershell
python run_backtest.py
```

The output now contains a `honest_stats` block:

```json
"honest_stats": {
  "bootstrap_ci_95": {"mean": 0.02, "lower": -0.11, "upper": 0.15, "n": 210},
  "deflated_sharpe": {"sharpe": 1.4, "sr0": 2.1, "deflated": 0.31},
  "cost_sensitivity": [{"cost_multiplier": 2.0, "still_profitable": false}],
  "is_statistically_significant": false,
  "significance_verdict": "NOT STATISTICALLY SIGNIFICANT: 95% CI on mean PnL includes zero"
}
```

**Stop here if `is_statistically_significant` is false.** That is the normal, honest outcome at
this sample size. Try more months of data before concluding anything.

---

## Step 3 — Paper trade (minimum 3–4 weeks)

```powershell
$env:AEGIS_MODE="PAPER_LIVE"
python run_cockpit.py
```

Then open `http://127.0.0.1:8080`.

Watch three numbers, not one:

| Metric | Where | What good looks like |
|---|---|---|
| Maker ratio | Execution panel | >80% (you want to be passive) |
| Leg flattens | Execution quality | near 0 (hedges should complete) |
| Net BTC beta | Portfolio | inside ±12%, ideally near 0 |

If the dashboard shows a **red UNTRAINED banner**, the model did not load. Re-run step 1.

---

## Step 4 — Compare paper vs testnet

```powershell
$env:AEGIS_MODE="TESTNET"
python run_cockpit.py
```

After a comparable period:

```powershell
python compare_paper_vs_testnet.py --paper data/paper_runs/run1.jsonl --testnet data/testnet_runs/run2.jsonl
```

If fill-rate gap > 10 pp or slippage gap > 1 bps, **calibrate the paper model before trusting
any paper statistic.** The script prints the exact knobs to change.

---

## Step 5 — Real money (only if steps 1–4 hold up)

Preconditions — all of them, not most:

- [ ] Backtest `is_statistically_significant = true` on ≥ 6 months of real data
- [ ] Paper ran ≥ 3 weeks with **positive** expectancy after fees
- [ ] Testnet fill rates within 10 pp of paper
- [ ] Live maker ratio > 70%
- [ ] Zero unhedged flattens in the last 7 days
- [ ] You can afford to lose 100% of the capital

Start with the smallest amount the exchange allows. Scale only on evidence.

---

## Emergency stop

```powershell
# Instant flatten + kill switch
curl -X POST http://127.0.0.1:8080/api/sentinel/flatten -H "X-Aegis-Pin: YOUR_PIN"
```

Or create the lockfile manually:
```powershell
New-Item -Path data\KILL_SWITCH_ACTIVE -ItemType File
```

The sentinel daemon watches this file and flattens independently of the main process.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `SECURITY: refusing to start on a public bind` | `AEGIS_HOST=0.0.0.0` with no strong PIN | Set `AEGIS_PIN` to 12+ random chars |
| Red `UNTRAINED` banner | No model or stale model | Run `train_meta.py` |
| `BACKTEST_DATA_UNAVAILABLE` | No internet / Binance blocked | Check connection; Bybit fallback is automatic in `sensory.py` |
| PIN locked out | 5 failed attempts | Wait 5 minutes |
| `pickle` warnings on boot | Old v2.x model file present | Delete `models/meta_labeler_fallback.pkl` |

---

## The rule

> If you cannot explain why it should make money, it will not make money.

v3.0 gives you the tools to answer that question. It does not answer it for you.
