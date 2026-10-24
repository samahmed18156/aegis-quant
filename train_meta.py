#!/usr/bin/env python3
"""
train_meta.py — AEGIS-QUANT v3.0 Offline Meta-Labeler Trainer
=============================================================
RUN THIS ON YOUR OWN MACHINE (it needs internet for real klines).

What it does
------------
1. Downloads REAL Binance USDT-perp klines in pages (default: 8 symbols x 6 months).
   Cached to data/training/ so re-runs are offline and reproducible.
2. Builds triple-barrier labels from real price paths (aegis/labeling.py).
3. Runs purged k-fold CV with embargo (no leakage).
4. Calibrates probabilities with isotonic regression.
5. Reports AUC, Brier score, a reliability curve, and feature importance.
6. Saves models/meta_labeler.onnx + models/meta_labeler_meta.json.

The metadata JSON is what makes the live engine honest: if it is missing or
stale, the engine reports backend="UNTRAINED" and trades SHADOW-ONLY.

Example
-------
    python train_meta.py --months 6 --symbols BTCUSDT ETHUSDT SOLUSDT XRPUSDT \\
        DOGEUSDT AVAXUSDT LINKUSDT SUIUSDT --interval 15m

    python train_meta.py --help
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "data" / "training"
MODELS_DIR = BASE_DIR / "models"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Feature contract — MUST stay identical to aegis.brain.FEATURE_NAMES order.
FEATURE_NAMES = [
    "primary_strength",
    "hurst_exponent",
    "vol_zscore",
    "spread_bps",
    "directional_mp_skew",
    "directional_ofi_z",
    "directional_cvd_div",
    "oi_flush_magnitude",
    "carry_tailwind_apr",
    "directional_btc_imp",
    "book_imbalance_aligned",
    "regime_alignment",
]

# Features that kline-only data CANNOT produce. They are set to a neutral value
# and explicitly declared in metadata so nobody mistakes this for full fidelity.
KLINE_NEUTRAL_FEATURES = {
    "spread_bps": 2.0,
    "directional_mp_skew": 0.0,
    "directional_ofi_z": 0.0,
    "directional_cvd_div": 0.0,
    "oi_flush_magnitude": 0.0,
    "carry_tailwind_apr": 0.0,
    "book_imbalance_aligned": 0.0,
}

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000,
}


# ----------------------------------------------------------------------
# Data download (paged, cached, real-only)
# ----------------------------------------------------------------------
async def fetch_klines_paged(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> List[List[float]]:
    import aiohttp

    step = INTERVAL_MS.get(interval, 900_000)
    rows: List[List[float]] = []
    cursor = start_ms
    url = "https://data-api.binance.vision/api/v3/klines"

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as sess:
        while cursor < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": str(cursor),
                "endTime": str(min(end_ms, cursor + step * 1000)),
                "limit": "1000",
            }
            try:
                async with sess.get(url, params=params) as resp:
                    if resp.status != 200:
                        await asyncio.sleep(0.35)
                        continue
                    batch = await resp.json()
            except Exception:
                await asyncio.sleep(0.35)
                continue
            if not batch:
                cursor += step * 1000
                continue
            rows.extend(
                [
                    [
                        float(r[0]),   # 0 open time
                        float(r[1]),   # 1 open
                        float(r[2]),   # 2 high
                        float(r[3]),   # 3 low
                        float(r[4]),   # 4 close
                        float(r[5]),   # 5 volume
                        float(r[9]),   # 9 TAKER BUY BASE VOLUME (was wrongly r[6]=close_time)
                    ]
                    for r in batch
                ]
            )
            cursor = int(batch[-1][0]) + step
            await asyncio.sleep(0.12)  # be polite to the public endpoint

    return rows


def cache_path(symbol: str, interval: str, months: int) -> Path:
    return TRAIN_DIR / f"{symbol}_{interval}_{months}m.json"


async def load_symbol(symbol: str, interval: str, months: int) -> Optional[List[List[float]]]:
    cp = cache_path(symbol, interval, months)
    if cp.exists():
        try:
            payload = json.loads(cp.read_text(encoding="utf-8"))
            if payload.get("source") == "binance_vision_real" and payload.get("rows"):
                print(f"  [cache] {symbol}: {len(payload['rows'])} bars")
                return payload["rows"]
        except Exception:
            cp.unlink(missing_ok=True)

    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(days=30 * months)
    print(f"  [net]   {symbol}: downloading {months} months of {interval} ...")
    rows = await fetch_klines_paged(symbol, interval, int(start.timestamp() * 1000), int(end.timestamp() * 1000))
    if len(rows) < 500:
        print(f"  [FAIL]  {symbol}: only {len(rows)} bars — skipping")
        return None

    cp.write_text(
        json.dumps({"source": "binance_vision_real", "symbol": symbol, "interval": interval, "rows": rows}),
        encoding="utf-8",
    )
    print(f"  [ok]    {symbol}: {len(rows)} bars cached")
    return rows


# ----------------------------------------------------------------------
# Features from klines only (shared contract with the live brain)
# ----------------------------------------------------------------------
def rolling_hurst(log_p: np.ndarray, idx: int, window: int = 40) -> float:
    if idx < window:
        return 0.50
    seg = log_p[idx - window: idx]
    xs, ys = [], []
    for lag in (2, 4, 8, 16):
        d = seg[lag:] - seg[:-lag]
        s = float(np.std(d))
        if s > 1e-12:
            xs.append(math.log(lag))
            ys.append(math.log(s))
    if len(xs) >= 3:
        return float(np.clip(np.polyfit(xs, ys, 1)[0], 0.18, 0.85))
    return 0.50


def variance_ratio(log_p: np.ndarray, idx: int, q: int = 4, window: int = 60) -> Tuple[float, float]:
    """v3.0 (7.3): variance-ratio statistic + approximate z-score (Lo-MacKinlay, homoskedastic).

    VR < 1 => mean reverting, VR > 1 => trending. Unlike a raw Hurst estimate on a
    short window, this comes with a significance measure.
    """
    if idx < window + q + 2:
        return 1.0, 0.0
    seg = log_p[idx - window: idx + 1]
    r1 = np.diff(seg)
    rq = seg[q:] - seg[:-q]
    var1 = float(np.var(r1, ddof=1))
    if var1 < 1e-14:
        return 1.0, 0.0
    vr = float(np.var(rq, ddof=1)) / (q * var1)
    n = len(r1)
    # Homoskedastic asymptotic variance of VR
    var_vr = (2.0 * (2.0 * q - 1.0) * (q - 1.0)) / (3.0 * q * max(n, 1))
    z = (vr - 1.0) / math.sqrt(max(var_vr, 1e-12))
    return vr, float(np.clip(z, -6.0, 6.0))


def make_feature_fn(klines: Dict[str, Dict[str, np.ndarray]]):
    log_p = {s: np.log(np.maximum(b["close"], 1e-9)) for s, b in klines.items()}
    btc_log = log_p.get("BTCUSDT")
    btc_close = klines["BTCUSDT"]["close"] if "BTCUSDT" in klines else None

    def feature_fn(symbol: str, i: int, all_klines):
        b = all_klines[symbol]
        closes, opens, highs, lows = b["close"], b["open"], b["high"], b["low"]
        if i < 60 or i >= len(closes) - 1:
            return None

        lp = log_p[symbol]
        rets = np.diff(lp[i - 24: i + 1])
        if len(rets) < 20 or np.std(rets) < 1e-10:
            return None

        h_ex = rolling_hurst(lp, i, 40)
        vr, vr_z = variance_ratio(lp, i, q=4, window=60)

        # vol z-score on 1-bar-realized vol
        seg = np.abs(np.diff(lp[i - 40: i + 1]))
        vol_z = float((seg[-1] - np.mean(seg)) / (np.std(seg) + 1e-9))

        ret_2 = (closes[i] - closes[i - 2]) / max(closes[i - 2], 1e-9) * 10_000.0
        ret_6 = (closes[i] - closes[i - 6]) / max(closes[i - 6], 1e-9) * 10_000.0
        vwap_12 = float(np.mean(closes[i - 12: i]))
        disloc = (closes[i] - vwap_12) / max(vwap_12, 1e-9) * 10_000.0

        # Side choice mirrors the live pods: fade dislocation, or follow it in trends.
        if disloc < -52.0 and closes[i] >= opens[i]:
            side = 1
        elif disloc > 52.0 and closes[i] <= opens[i]:
            side = -1
        elif ret_6 > 45.0 and h_ex >= 0.545:
            side = 1
        elif ret_6 < -45.0 and h_ex >= 0.545:
            side = -1
        else:
            return None

        btc_imp = 0.0
        if btc_log is not None:
            btc_imp = float((btc_log[i] - btc_log[i - 2]) * 10_000.0) if i < len(btc_log) else 0.0
            btc_imp = float(np.clip(btc_imp, -200.0, 200.0))

        regime_align = 1.0 if h_ex >= 0.545 else 0.25
        strength = min(3.0, abs(disloc) / 50.0 + abs(vol_z) * 0.25)

        feat = np.array(
            [
                strength,
                h_ex,
                vol_z,
                KLINE_NEUTRAL_FEATURES["spread_bps"],
                KLINE_NEUTRAL_FEATURES["directional_mp_skew"],
                KLINE_NEUTRAL_FEATURES["directional_ofi_z"],
                KLINE_NEUTRAL_FEATURES["directional_cvd_div"],
                KLINE_NEUTRAL_FEATURES["oi_flush_magnitude"],
                KLINE_NEUTRAL_FEATURES["carry_tailwind_apr"],
                side * btc_imp,
                KLINE_NEUTRAL_FEATURES["book_imbalance_aligned"],
                regime_align,
            ],
            dtype=np.float32,
        )
        return feat, side

    return feature_fn


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the AEGIS meta-labeler on REAL klines.")
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--interval", type=str, default="15m")
    ap.add_argument(
        "--symbols", nargs="+",
        default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "SUIUSDT"],
    )
    ap.add_argument("--target-bps", type=float, default=45.0)
    ap.add_argument("--stop-bps", type=float, default=90.0)
    ap.add_argument("--max-hold-bars", type=int, default=12)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--embargo-bars", type=int, default=6)
    ap.add_argument("--out-prefix", type=str, default="meta_labeler")
    args = ap.parse_args()

    print("=" * 68)
    print(" AEGIS-QUANT v3.0 — Meta-Labeler Training (REAL DATA ONLY)")
    print("=" * 68)

    from aegis.labeling import build_dataset, purged_split_by_label_end

    # 1) Download / cache
    print(f"\n[1/6] Loading {len(args.symbols)} symbols x {args.months} months @ {args.interval}")
    raw: Dict[str, List[List[float]]] = {}
    for sym in args.symbols:
        rows = asyncio.run(load_symbol(sym, args.interval, args.months))
        if rows:
            raw[sym] = rows
    if len(raw) < 3:
        print("\nFATAL: fewer than 3 symbols downloaded. Cannot build a cross-sectional model.")
        print("Check your internet connection and re-run.")
        return 1

    klines: Dict[str, Dict[str, np.ndarray]] = {}
    data_hash = hashlib.sha256()
    min_len = min(len(r) for r in raw.values())
    for sym, rows in raw.items():
        trunc = rows[:min_len]  # align to a common length
        if len(trunc[0]) < 7:
            raise SystemExit(
                f"CACHE TOO OLD for {sym}: cached rows have {len(trunc[0])} fields but 7 are required.\n"
                "Delete data/training/ and re-run train_meta.py so taker-buy flow is captured."
            )
        klines[sym] = {
            "open": np.array([r[1] for r in trunc], dtype=np.float64),
            "high": np.array([r[2] for r in trunc], dtype=np.float64),
            "low": np.array([r[3] for r in trunc], dtype=np.float64),
            "close": np.array([r[4] for r in trunc], dtype=np.float64),
            "volume": np.array([r[5] for r in trunc], dtype=np.float64),
            "taker_buy": np.array([r[6] for r in trunc], dtype=np.float64),
        }
        data_hash.update(sym.encode())
        data_hash.update(np.asarray(trunc[-1], dtype=np.float64).tobytes())

    # 2) Labels
    print("\n[2/6] Building triple-barrier labels ...")
    feature_fn = make_feature_fn(klines)
    X, y, label_end = build_dataset(
        klines, feature_fn,
        target_bps=args.target_bps, stop_bps=args.stop_bps,
        max_hold_bars=args.max_hold_bars, cost_bps=2.0, min_bars=60,
    )
    print(f"  samples={len(X)}  positives={int(y.sum())}  base_rate={y.mean():.3f}" if len(X) else "  NO SAMPLES")
    if len(X) < 500:
        print("\nFATAL: fewer than 500 labelled samples. Extend --months or add --symbols.")
        return 1

    # 3) Purged CV
    print(f"\n[3/6] Purged k-fold CV ({args.n_splits} folds, embargo {args.embargo_bars} bars)")
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score

    splits = purged_split_by_label_end(label_end, n_splits=args.n_splits, embargo_bars=args.embargo_bars)
    if not splits:
        print("FATAL: could not build purged splits (not enough samples).")
        return 1

    aucs, briers = [], []
    oof_pred = np.full(len(y), np.nan, dtype=np.float64)
    importances = np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    for k, (tr, te) in enumerate(splits, 1):
        clf = GradientBoostingClassifier(
            n_estimators=160, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=42 + k
        )
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        oof_pred[te] = p
        a = roc_auc_score(y[te], p) if len(np.unique(y[te])) > 1 else 0.5
        b = brier_score_loss(y[te], p)
        aucs.append(a)
        briers.append(b)
        importances += clf.feature_importances_
        print(f"  fold {k}: n_train={len(tr):5d} n_test={len(te):4d}  AUC={a:.4f}  Brier={b:.4f}")

    print(f"\n  MEAN AUC   = {np.mean(aucs):.4f} (std {np.std(aucs):.4f})")
    print(f"  MEAN Brier = {np.mean(briers):.4f}  (lower is better; 0.25 = coin flip)")
    if np.mean(aucs) < 0.53:
        print("\n  WARNING: AUC ~= 0.50 means the model has essentially NO predictive power.")
        print("  This is normal on kline-only features. Do NOT trade this live.")

    # 4) Isotonic calibration on OOF predictions
    print("\n[4/6] Isotonic calibration on out-of-fold predictions")
    mask = ~np.isnan(oof_pred)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_pred[mask], y[mask])
    calib = iso.predict(oof_pred[mask])
    calib_auc = roc_auc_score(y[mask], calib) if len(np.unique(y[mask])) > 1 else 0.5
    calib_brier = brier_score_loss(y[mask], calib)
    print(f"  calibrated AUC={calib_auc:.4f}  Brier={calib_brier:.4f}")

    # 5) Reliability curve
    print("\n[5/6] Reliability curve (predicted vs actual hit rate)")
    bins = np.linspace(0.0, 1.0, 11)
    idx = np.digitize(calib, bins) - 1
    for b in range(10):
        sel = idx == b
        if sel.sum() >= 20:
            print(f"  p in [{bins[b]:.1f},{bins[b+1]:.1f}): n={int(sel.sum()):5d}  "
                  f"predicted={calib[sel].mean():.3f}  actual={y[mask][sel].mean():.3f}")

    print("\n  Feature importance:")
    imp = importances / max(importances.sum(), 1e-9)
    for name, v in sorted(zip(FEATURE_NAMES, imp), key=lambda x: -x[1]):
        bar = "#" * int(v * 50)
        print(f"    {name:24s} {v*100:5.1f}%  {bar}")

    # 6) Fit final model + export ONNX
    print("\n[6/6] Fitting final model on all data and exporting ONNX")
    final = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=7
    )
    final.fit(X, y)

    onnx_path = MODELS_DIR / f"{args.out_prefix}.onnx"
    meta_path = MODELS_DIR / f"{args.out_prefix}_meta.json"
    exported = False
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        onnx_model = convert_sklearn(
            final,
            initial_types=[("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))],
            options={id(final): {"zipmap": False}},
        )
        onnx_path.write_bytes(onnx_model.SerializeToString())
        exported = True
        print(f"  saved {onnx_path}  ({onnx_path.stat().st_size/1024:.1f} KB)")
    except ImportError:
        print("  WARNING: skl2onnx not installed -> ONNX export skipped.")
        print("           pip install skl2onnx onnxruntime")
    except Exception as exc:
        print(f"  WARNING: ONNX export failed: {exc}")

    now = dt.datetime.now()
    meta = {
        "version": "3.0",
        "trained_at": now.isoformat(timespec="seconds"),
        "data_source": "binance_vision_real_klines",
        "data_range": f"{args.months} months @ {args.interval} ending {now.date().isoformat()}",
        "data_hash": data_hash.hexdigest()[:32],
        "symbols": sorted(klines.keys()),
        "n_samples": int(len(X)),
        "base_rate": round(float(y.mean()), 4),
        "features": FEATURE_NAMES,
        "kline_neutral_features": KLINE_NEUTRAL_FEATURES,
        "cv": {
            "scheme": "purged_kfold_by_label_end_with_embargo",
            "n_splits": len(splits),
            "embargo_bars": args.embargo_bars,
            "mean_auc": round(float(np.mean(aucs)), 4),
            "std_auc": round(float(np.std(aucs)), 4),
            "mean_brier": round(float(np.mean(briers)), 4),
        },
        "calibration": {
            "method": "isotonic_on_oof",
            "auc": round(float(calib_auc), 4),
            "brier": round(float(calib_brier), 4),
        },
        "labeling": {
            "method": "triple_barrier",
            "target_bps": args.target_bps,
            "stop_bps": args.stop_bps,
            "max_hold_bars": args.max_hold_bars,
            "cost_bps": 2.0,
        },
        "feature_importance": {
            n: round(float(v), 5) for n, v in zip(FEATURE_NAMES, imp)
        },
        "onnx_exported": exported,
        "honesty_notes": [
            "Trained on OHLCV only. 7 of 12 features are neutral constants (no L2 book data).",
            "Purged CV is used because triple-barrier labels overlap in time.",
            "AUC near 0.50 means no edge — do not deploy.",
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  saved {meta_path}")

    # Copy to the canonical filenames the engine loads
    if exported and args.out_prefix == "meta_labeler":
        print("\n  Engine will now load this model at boot.")

    print("\n" + "=" * 68)
    print(" DONE. Next steps:")
    print("   1. python run_backtest.py")
    print("   2. python run_cockpit.py   (paper mode)")
    print("   3. Only after weeks of paper trading, consider real money.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
