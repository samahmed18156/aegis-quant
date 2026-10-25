# AEGIS-QUANT v3.0.5 — DEPLOYMENT GUIDE (Render)

**Read step 1 before you push. v3.0.1 will refuse to boot if your PIN is weak.**

> **Windows blocking `push_cloud.ps1`?** ("cannot be loaded... not digitally signed")
> Use **`deploy.bat`** instead — double-click it. It bypasses the execution policy
> for one run only and does the whole deploy. Or run:
> ```powershell
> powershell -ExecutionPolicy Bypass -File .\push_cloud.ps1
> ```

---

## What changes on the live site

| | v2.9 (now) | v3.0.1 (after deploy) |
|---|---|---|
| Version | 2.9 | 3.0.1 |
| Model | Synthetic formula ("trained") | **UNTRAINED → shadow-only** |
| Real orders | Possible | **Impossible until you train** |
| Equity | $148.52 | Resets to **$150.00** (ephemeral disk) |
| Control PIN | Any, including `2468` | **8+ chars, letter + digit** |
| `/api/config/keys` | Exists | **Removed (404)** |
| Bind | 0.0.0.0 | 0.0.0.0 (auto-detected on Render) |

The live site will run **shadow-only** after deploy. It scans, computes signals, and
simulates pairs — but places **zero real orders**. That is the correct, safe state
until you run `train_meta.py`.

---

## STEP 1 — Fix your PIN first (do this BEFORE pushing)

Go to: **Render Dashboard → aegis-quant-live → Environment**

Find `AEGIS_PIN`. Look at its value:

- **If it is `2468`, `1234`, or anything under 8 characters → v3.0 will crash-loop.**
- Set it to something like `Xk7mQp2vLr9t` (12+ random chars, letters **and** digits).

Rules v3.0 enforces:
```
length >= 8
contains at least one LETTER
contains at least one DIGIT
not one of: 2468, 12345678, 00000000, password
```

**Write your new PIN down.** You need it for the dashboard controls.

Also confirm these exist (add if missing):

| Key | Value |
|---|---|
| `AEGIS_MODE` | `PAPER_LIVE` |
| `AEGIS_INITIAL_EQUITY` | `150` |

> You do **not** need `AEGIS_HOST`. v3.0 detects Render automatically and binds `0.0.0.0`.

---

## STEP 1b — Your model result (AUC 0.4967)

Your training returned **AUC 0.4967**. That is a **coin flip** — the model has no edge,
and v3.0.1 now detects this automatically.

**What happens:** the engine reports `UNTRAINED_LOW_AUC` and forces shadow-only, so no
real orders are possible. The dashboard banner explains it. This is correct behaviour.

**Do NOT interpret this as a broken trainer.** It was verified three ways:

| Feature set | CV AUC |
|---|---|
| Price-only | 0.4920 |
| + real order flow + cross-sectional | 0.4973 |
| Pair-spread target | 0.5017 |
| Shuffled-label control (leak check) | 0.5000 |

All ≈ 0.50 with a clean control. The features simply do not predict a 45 bps barrier
on 15m crypto. Deploy anyway — it is safe, it just will not trade.

---

## STEP 1c — Two env vars your live service is missing

The first successful deploy reported `equity: $10000` and `backend: UNTRAINED`.
Both are configuration, not bugs.

**Equipment:** Render → Environment → add:

| Key | Value | Why |
|---|---|---|
| `AEGIS_INITIAL_EQUITY` | `150` | default is 10000; without this the cockpit simulates a $10k account |
| `AEGIS_HOST` | `0.0.0.0` | explicit bind (auto-detection also works as of v3.0.3) |

**Model:** `backend: UNTRAINED` (not `UNTRAINED_LOW_AUC`) means the model files
were never uploaded — `.gitignore` excludes `models/*.onnx` and `models/*.json`.
That is intentional and harmless: your model scored AUC 0.4967, so it would be
refused as `UNTRAINED_LOW_AUC` anyway. Either state is shadow-only.

To ship the model anyway (it will still be refused):
```powershell
git add -f models/meta_labeler.onnx models/meta_labeler_meta.json
git commit -m "add meta-labeler (AUC 0.4967, refused by quality gate)"
git push
```

---

## STEP 2 — Pre-flight check on your PC

```powershell
cd $HOME\Downloads\AEGIS-QUANT-v3.0
python preflight.py --pin "Xk7mQp2vLr9t"
```

Expected tail:
```
 RESULT: 20 ok, 4 warnings, 0 failures
 READY TO DEPLOY.
```

Warnings about "no trained model" and "shadow-only" are **expected and safe**.

---

## STEP 3 — Push to GitHub (one command)

```powershell
cd $HOME\Downloads\AEGIS-QUANT-v3.0; .\push_cloud.ps1
```

Render auto-deploys on push. The build takes ~2–4 minutes.

---

## STEP 4 — Verify the deploy

```powershell
python preflight.py --url https://aegis-quant-live-4xjk.onrender.com --pin "Xk7mQp2vLr9t"
```

Expected:
```
  [OK]  /api/health -> 200, version=3.0
  [OK]  running v3.0
  [OK]  training backend = UNTRAINED
 [WARN] SHADOW-ONLY active (no trained model) — safe, no real orders
  [OK]  coins streaming = 20
  [OK]  flatten without PIN -> 401 (good)
  [OK]  /api/config/keys -> 404 (good, gone)
  [OK]  PIN accepted -> 200
```

If `/api/health` fails, the service is crash-looping — see Troubleshooting.

---

## STEP 5 — Open the dashboard

Visit `https://aegis-quant-live-4xjk.onrender.com`

You should see a **red banner** at the top:

> **SHADOW-ONLY MODE** — no real-trained model. Run `python train_meta.py --months 6`.
> No real orders can be placed until a valid, fresh ONNX model is loaded.

That banner is **not an error**. It is the system being honest.

---

## Troubleshooting

### Service won't start / 502 error
Check Render logs. Look for:
```
SECURITY: AEGIS_HOST=0.0.0.0 (public bind) requires AEGIS_PIN with 8+ characters
```
**Fix:** Step 1 — your PIN is missing or weak.

### Pin error in logs
```
SECURITY: AEGIS_PIN is invalid.
  Required: at least 8 characters, containing BOTH a letter and a digit.
```
**Fix:** Same. Update `AEGIS_PIN` in Render Environment, then **Manual Deploy → Clear build cache & deploy**.

### Build fails on `onnxruntime`
The free tier has limited memory. If `pip install onnxruntime` OOMs, remove it from
`requirements.txt` — v3.0 runs fine without it (falls back to `UNTRAINED`).

### Version still shows 2.9
Deploy may still be building, or Render is serving the previous instance. Wait 3
minutes and re-run step 4. Check the Render dashboard for "Live" status.

### Equity shows $148.52 instead of $150
An old checkpoint restored. Use the dashboard's **$150 preset** button (Tab 5,
requires PIN) to reset cleanly.

---

## After the deploy — what now

The live site is now a **shadow-mode evidence collector**. It is not making money
and cannot lose money. Its job is to prove whether the edge exists.

Next steps, in order:

```powershell
# On your PC, not Render (needs internet + memory)
cd AEGIS-QUANT-v3.0
python train_meta.py --months 6
python run_backtest.py
```

Then read the **STATISTICAL HONESTY PANEL**. If it says
`NOT STATISTICALLY SIGNIFICANT`, do not deploy the model and do not trade real money.
Run more months of data instead.

To deploy a trained model later, commit `models/meta_labeler.onnx` and
`models/meta_labeler_meta.json` — but note `.gitignore` excludes them by default,
so you must `git add -f` them explicitly.

---

## Rollback

If v3.0 misbehaves, restore v2.9 in 60 seconds:

```powershell
git revert HEAD --no-edit
git push
```

Render redeploys the previous commit automatically.

---

## Free-tier notes

- Spins down after 15 min of no traffic → keep the UptimeRobot 5-min ping on `/api/health`.
- Ephemeral disk: every redeploy wipes `data/` and `models/`. State resets to $150.
- To persist across deploys, create a free Upstash Redis DB and set
  `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN`.
