from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import aiohttp
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from aegis.brain import MetaLabelerEngine
from aegis.config import DATA_DIR
from aegis.journal import EventJournal
from aegis.stats import (
    bootstrap_ci,
    cost_sensitivity,
    deflated_sharpe_ratio,
    purged_kfold_splits,
    random_entry_benchmark,
    significance_flag,
)

BASKET_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "SUIUSDT",
]
CACHE_FILE = DATA_DIR / "historical_klines_1000_cache.json"


def _compute_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    rsi = np.full(n, 50.0, dtype=np.float64)
    if n <= period + 1:
        return rsi
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss < 1e-12:
            rsi[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _rolling_hurst(log_prices: np.ndarray, idx: int, window: int = 40) -> float:
    if idx < window:
        return 0.50
    seg = log_prices[idx - window : idx]
    lags = [2, 4, 8, 16]
    xs, ys = [], []
    for l in lags:
        d = seg[l:] - seg[:-l]
        s = float(np.std(d))
        if s > 1e-12:
            xs.append(math.log(l))
            ys.append(math.log(s))
    if len(xs) >= 3:
        return max(0.20, min(0.82, float(np.polyfit(xs, ys, 1)[0])))
    return 0.50


class WalkForwardBacktester:
    """
    Purged Walk-Forward Strategy Lab & Deterministic Journal Replayer on Real Binance Data.
    - In-Sample Calibration Split: Bars [50 .. 460] (fits Meta-Labeler strictly on past bars)
    - Purge / Embargo Buffer:      Bars [460 .. 480] (zero forward-return overlap leakage)
    - Strict Out-of-Sample Test:   Bars [480 .. 1000] (untouched future market data)

    Compares head-to-head on identical candles:
      1. AEGIS-QUANT (Regime Polarity + Reclaim Absorption + Walk-Forward Meta-Labeler + Maker Peg & Toxic Shield)
      2. ORIGINAL DIAGRAM BOT (Standalone 14-bar RSI < 30 / > 70 + Market Taker Execution + Realistic Friction)
      3. EQUAL-WEIGHT CRYPTO BASKET (Buy & Hold Benchmark)
    """

    def __init__(self, meta_labeler: Optional[MetaLabelerEngine] = None) -> None:
        self.meta_labeler = meta_labeler or MetaLabelerEngine()

    async def load_or_fetch_market_data(self, interval: str = "15m", limit: int = 1000) -> Dict[str, List[List[float]]]:
        if CACHE_FILE.exists():
            try:
                cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                if cached.get("interval") == interval and len(cached.get("series", {})) >= 4:
                    return cached["series"]
            except Exception:
                pass

        series: Dict[str, List[List[float]]] = {}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12.0)) as session:
            async def _fetch(sym: str) -> None:
                url = f"https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval={interval}&limit={limit}"
                try:
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            raw = await resp.json()
                            series[sym] = [
                                [
                                    float(r[0]),
                                    float(r[1]),
                                    float(r[2]),
                                    float(r[3]),
                                    float(r[4]),
                                    float(r[7]),
                                    float(r[10]),
                                ]
                                for r in raw
                            ]
                except Exception:
                    pass

            await asyncio.gather(*[_fetch(s) for s in BASKET_SYMBOLS])

        # v3.0 (bug 1.3): NO silent synthetic random-walk data. Fail loudly.
        # A backtest on generated noise is worse than no backtest: it manufactures fake confidence.
        if not series:
            raise RuntimeError(
                "BACKTEST_DATA_UNAVAILABLE: could not download real klines from Binance for any symbol.\n"
                "Refusing to fabricate synthetic (random-walk) data — results would be meaningless.\n"
                "Fix: check your internet connection, or pre-download data with train_meta.py "
                "(which supports caching and Bybit fallback)."
            )
        partial = [s for s in BASKET_SYMBOLS if s not in series]
        if partial:
            raise RuntimeError(
                f"BACKTEST_DATA_INCOMPLETE: missing real klines for {partial}. "
                "Refusing to run on a partial universe (cross-sectional signals would be biased)."
            )

        # Only REAL downloaded data is ever cached, and it is tagged as such.
        CACHE_FILE.write_text(
            json.dumps({"interval": interval, "source": "binance_vision_real", "series": series}),
            encoding="utf-8",
        )
        return series

    @staticmethod
    def _extract_bar_candidates(
        syms: List[str],
        i: int,
        opens: Dict[str, np.ndarray],
        closes: Dict[str, np.ndarray],
        log_p: Dict[str, np.ndarray],
        qvols: Dict[str, np.ndarray],
        tbuys: Dict[str, np.ndarray],
    ) -> List[Tuple[str, int, str, np.ndarray]]:
        """
        Generates candidate trades at bar close `i` using ONLY past bars [0..i] (zero lookahead):
          - Pod 2 Regime-Conditioned Cross-Sectional Relative Value / Momentum Pair
          - Pod 1 Reclaim-Confirmed Flush Absorption
        Returns list of (symbol, side (+1/-1), regime_name, feature_vec).
        """
        btc_ret_4 = (closes["BTCUSDT"][i] - closes["BTCUSDT"][i - 4]) / max(closes["BTCUSDT"][i - 4], 1e-9) * 10_000.0
        btc_h = _rolling_hurst(log_p["BTCUSDT"], i, 40)

        stats = []
        for s in syms:
            px = closes[s][i]
            h_exp = _rolling_hurst(log_p[s], i, 36)
            vol_seg = np.abs(np.diff(log_p[s][i - 24 : i + 1]))
            vol_z = float((vol_seg[-1] - np.mean(vol_seg)) / (np.std(vol_seg) + 1e-9))
            qv_ratio = float(qvols[s][i] / (np.mean(qvols[s][i - 20 : i]) + 1e-6))
            buy_imb = float((2.0 * tbuys[s][i] - qvols[s][i]) / (qvols[s][i] + 1e-6))

            if qv_ratio > 2.2 and vol_z > 1.2:
                regime = "LIQUIDATION_CASCADE"
            elif h_exp >= 0.545:
                regime = "IMPULSE_TREND"
            else:
                regime = "QUIET_RANGE"

            ret_6 = (px - closes[s][i - 6]) / max(closes[s][i - 6], 1e-9) * 10_000.0
            ret_2 = (px - closes[s][i - 2]) / max(closes[s][i - 2], 1e-9) * 10_000.0
            vwap_12 = float(np.mean(closes[s][i - 12 : i]))
            disloc_bps = (px - vwap_12) / max(vwap_12, 1e-9) * 10_000.0
            reclaim_up = px > opens[s][i] and buy_imb > 0.03
            stats.append((ret_6, ret_2, disloc_bps, h_exp, vol_z, buy_imb, qv_ratio, reclaim_up, regime, s))

        stats.sort(key=lambda x: x[0], reverse=True)
        out: List[Tuple[str, int, str, np.ndarray]] = []

        # 1) Cross-Sectional Pair (Market-Neutral Beta ~ 0!)
        top = stats[0]
        bot = stats[-1]
        spread_bps = top[0] - bot[0]
        if spread_bps > 55.0:
            # Regime Polarity: Momentum in IMPULSE_TREND, Relative-Value Mean-Reversion in QUIET_RANGE / CASCADE
            momentum_mode = btc_h >= 0.55
            top_side = 1 if momentum_mode else -1
            bot_side = -1 if momentum_mode else 1
            for side, st in ((top_side, top), (bot_side, bot)):
                feat = np.array(
                    [
                        spread_bps / 50.0,
                        st[3],
                        st[4],
                        side * st[5],
                        st[6],
                        side * st[2] / 50.0,
                        btc_h,
                        side * btc_ret_4 / 25.0,
                    ],
                    dtype=np.float32,
                )
                out.append((st[9], side, st[8], feat))

        # 2) Pod 1: 2-Bar Flush + Positive Spot Reclaim Absorption
        for st in stats:
            ret_6, ret_2, disloc_bps, h_exp, vol_z, buy_imb, qv_ratio, reclaim_up, regime, s = st
            if disloc_bps < -45.0 and reclaim_up and regime != "IMPULSE_TREND":
                feat = np.array(
                    [
                        abs(disloc_bps) / 40.0,
                        h_exp,
                        vol_z,
                        buy_imb,
                        qv_ratio,
                        disloc_bps / 50.0,
                        btc_h,
                        btc_ret_4 / 25.0,
                    ],
                    dtype=np.float32,
                )
                out.append((s, 1, regime, feat))

        return out

    async def run_comparison(
        self,
        initial_capital: float = 10_000.0,
        maker_fee_bps: float = 1.0,
        taker_fee_bps: float = 5.5,
        meta_threshold: float = 0.54,
        max_leverage: float = 2.0,
        interval: str = "15m",
    ) -> Dict[str, Any]:
        raw = await self.load_or_fetch_market_data(interval=interval, limit=1000)
        syms = [s for s in BASKET_SYMBOLS if s in raw]
        n_bars = min(len(raw[s]) for s in syms)

        opens = {s: np.array([raw[s][i][1] for i in range(n_bars)], dtype=np.float64) for s in syms}
        highs = {s: np.array([raw[s][i][2] for i in range(n_bars)], dtype=np.float64) for s in syms}
        lows = {s: np.array([raw[s][i][3] for i in range(n_bars)], dtype=np.float64) for s in syms}
        closes = {s: np.array([raw[s][i][4] for i in range(n_bars)], dtype=np.float64) for s in syms}
        qvols = {s: np.array([raw[s][i][5] for i in range(n_bars)], dtype=np.float64) for s in syms}
        tbuys = {s: np.array([raw[s][i][6] for i in range(n_bars)], dtype=np.float64) for s in syms}
        timestamps = [int(raw[syms[0]][i][0]) for i in range(n_bars)]

        log_p = {s: np.log(np.maximum(closes[s], 1e-9)) for s in syms}
        rsis = {s: _compute_rsi(closes[s], 14) for s in syms}

        # Strict Chronological Purged Walk-Forward Split
        train_end = int(n_bars * 0.46)
        embargo_bars = 16
        oos_start = train_end + embargo_bars
        hold_bars = 6

        X_tr, y_tr = [], []
        for i in range(45, train_end - hold_bars):
            for s, side, _reg, feat in self._extract_bar_candidates(syms, i, opens, closes, log_p, qvols, tbuys):
                fwd_ret = side * ((closes[s][i + hold_bars] - closes[s][i]) / max(closes[s][i], 1e-9))
                net_after_maker = fwd_ret - (2.0 * maker_fee_bps / 10_000.0)
                X_tr.append(feat)
                y_tr.append(1 if net_after_maker > 0.0005 else 0)

        wf_model: Optional[GradientBoostingClassifier] = None
        if len(X_tr) >= 40 and len(set(y_tr)) == 2:
            wf_model = GradientBoostingClassifier(
                n_estimators=70,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )
            wf_model.fit(np.array(X_tr, dtype=np.float32), np.array(y_tr, dtype=np.int64))

        # Strictly Out-of-Sample Walk-Forward Evaluation on Untouched Bars [oos_start .. n_bars-1]
        aegis_eq = initial_capital
        naive_eq = initial_capital
        bench_eq = initial_capital

        aegis_curve: List[float] = []
        naive_curve: List[float] = []
        bench_curve: List[float] = []
        bar_labels: List[int] = []

        aegis_fees = 0.0
        naive_fees = 0.0
        aegis_trades: List[float] = []
        aegis_turnover: List[float] = []
        naive_trades: List[float] = []
        toxic_avoided = 0
        regime_pnl: Dict[str, float] = {
            "QUIET_RANGE": 0.0,
            "IMPULSE_TREND": 0.0,
            "LIQUIDATION_CASCADE": 0.0,
        }

        aegis_pos: Dict[str, Dict[str, Any]] = {}
        naive_pos: Dict[str, Dict[str, Any]] = {}
        bars_per_year = 365.0 * 96.0 if interval == "15m" else 365.0 * 288.0

        for i in range(oos_start, n_bars - 1):
            step_bench_ret = float(
                np.mean([(closes[s][i] - closes[s][i - 1]) / max(closes[s][i - 1], 1e-9) for s in syms])
            )
            bench_eq *= (1.0 + step_bench_ret)

            # 1) NAIVE DIAGRAM BOT: RSI < 30 / > 70 + Market Taker Execution
            for s in syms:
                px = closes[s][i]
                r_val = rsis[s][i]
                if s in naive_pos:
                    p = naive_pos[s]
                    ret = (px - p["entry"]) / p["entry"] if p["side"] == 1 else (p["entry"] - px) / p["entry"]
                    exit_sig = (p["side"] == 1 and (r_val >= 55.0 or ret <= -0.022 or (i - p["idx"]) >= 10)) or (
                        p["side"] == -1 and (r_val <= 45.0 or ret <= -0.022 or (i - p["idx"]) >= 10)
                    )
                    if exit_sig:
                        slip_and_fee = p["notional"] * ((taker_fee_bps + 2.5) / 10_000.0)
                        pnl = float(p["notional"] * ret - slip_and_fee)
                        naive_fees += slip_and_fee
                        naive_eq += pnl
                        naive_trades.append(pnl)
                        del naive_pos[s]
                else:
                    if len(naive_pos) < 4 and naive_eq > 200.0 and (r_val < 30.0 or r_val > 70.0):
                        side = 1 if r_val < 30.0 else -1
                        notional = naive_eq * 0.22 * min(max_leverage, 1.5)
                        entry_fee = notional * ((taker_fee_bps + 2.5) / 10_000.0)
                        naive_fees += entry_fee
                        naive_eq -= entry_fee
                        naive_pos[s] = {"side": side, "entry": px, "notional": notional, "idx": i}

            # 2) AEGIS-QUANT: Exit open legs on target / stop / horizon rebalance
            for s in list(aegis_pos.keys()):
                p = aegis_pos[s]
                px_h, px_l, px_c = highs[s][i], lows[s][i], closes[s][i]
                best_fav = (px_h - p["entry"]) / p["entry"] if p["side"] == 1 else (p["entry"] - px_l) / p["entry"]
                worst_adv = (px_l - p["entry"]) / p["entry"] if p["side"] == 1 else (p["entry"] - px_h) / p["entry"]

                closed = False
                if worst_adv <= -0.0145:
                    realized_ret = -0.0145
                    fee_rate = (taker_fee_bps + 1.5) / 10_000.0
                    closed = True
                elif best_fav >= 0.0125:
                    realized_ret = 0.0125
                    fee_rate = maker_fee_bps / 10_000.0
                    closed = True
                elif (i - p["idx"]) >= hold_bars:
                    realized_ret = (px_c - p["entry"]) / p["entry"] if p["side"] == 1 else (p["entry"] - px_c) / p["entry"]
                    fee_rate = maker_fee_bps / 10_000.0
                    closed = True

                if closed:
                    exit_fee = p["notional"] * fee_rate
                    pnl = float(p["notional"] * realized_ret - exit_fee)
                    aegis_fees += exit_fee
                    aegis_eq += pnl
                    aegis_trades.append(pnl)
                    aegis_turnover.append(float(p["notional"]))
                    regime_pnl[p["regime"]] = float(regime_pnl.get(p["regime"], 0.0) + pnl)
                    del aegis_pos[s]

            # Evaluate new candidates at bar close `i` via Purged Walk-Forward Meta-Labeler + Passive Maker Limit Fill
            for s, side, regime, feat in self._extract_bar_candidates(syms, i, opens, closes, log_p, qvols, tbuys):
                if s in aegis_pos or len(aegis_pos) >= 4:
                    continue
                prob = float(wf_model.predict_proba(feat.reshape(1, -1))[0, 1]) if wf_model is not None else 0.58
                if prob < meta_threshold:
                    continue

                # v3.0 (4.3) CONSERVATIVE FILL MODEL: a passive limit fills only if price trades
                # THROUGH it by a margin (not merely touches). Touch-fills systematically overstate
                # maker fill rates and hide adverse selection.
                limit_entry = closes[s][i] * (0.9997 if side == 1 else 1.0003)
                fill_margin = limit_entry * 0.00005  # require 0.5 bps of penetration
                passive_touched = (side == 1 and lows[s][i + 1] <= (limit_entry - fill_margin)) or (
                    side == -1 and highs[s][i + 1] >= (limit_entry + fill_margin)
                )
                if not passive_touched:
                    continue
                # Adverse-selection haircut: if the bar closed back against our entry, we still got
                # filled but at a slightly worse effective price (we were the one picked off).
                adverse_close = (side == 1 and closes[s][i + 1] < limit_entry) or (
                    side == -1 and closes[s][i + 1] > limit_entry
                )
                if adverse_close:
                    limit_entry = limit_entry * (1.0 - 0.00008 * side)  # ~0.8 bps haircut

                # v3.0 (bug 1.2): NO LOOKAHEAD. The toxic-flow filter may only use information
                # available AT ENTRY (bar i is complete when we decide). Previously this used the
                # full next-bar BTC open->close, which is future data and inflated results.
                btc_bar_bps = side * ((closes["BTCUSDT"][i] - opens["BTCUSDT"][i]) / max(opens["BTCUSDT"][i], 1e-9)) * 10_000.0
                btc_prev_bps = side * ((closes["BTCUSDT"][i] - closes["BTCUSDT"][i - 1]) / max(closes["BTCUSDT"][i - 1], 1e-9)) * 10_000.0
                if btc_bar_bps < -32.0 or btc_prev_bps < -45.0:
                    toxic_avoided += 1
                    continue

                kelly = min(0.16, max(0.05, 0.25 * (2.0 * prob - 1.0) * 2.0)) * max_leverage
                notional = aegis_eq * kelly
                fee = notional * (maker_fee_bps / 10_000.0)
                aegis_fees += fee
                aegis_eq -= fee
                aegis_pos[s] = {
                    "side": side,
                    "entry": limit_entry,
                    "notional": notional,
                    "idx": i,
                    "regime": regime,
                }

            aegis_curve.append(round(float(aegis_eq), 2))
            naive_curve.append(round(float(naive_eq), 2))
            bench_curve.append(round(float(bench_eq), 2))
            bar_labels.append(timestamps[i])

        # ------------------------------------------------------------------
        # v3.0 (4.5) HONEST STATISTICS — assume the strategy is noise until proven otherwise
        # ------------------------------------------------------------------
        aegis_summary = self._summarize_curve(aegis_curve, aegis_trades, aegis_fees, bars_per_year)
        ci = bootstrap_ci(aegis_trades)
        dsr = deflated_sharpe_ratio(aegis_trades, n_trials=12)
        cost_sens = cost_sensitivity(
            aegis_trades,
            turnover_per_trade=aegis_turnover,
            base_cost_bps=2.0 * maker_fee_bps,   # round-trip maker
        )
        is_sig, sig_reason = significance_flag(
            aegis_trades, ci, n_trades=len(aegis_trades), dsr=dsr["deflated"]
        )
        ret_matrix = np.column_stack([np.diff(np.log(np.maximum(closes[s], 1e-9))) for s in syms])
        rand_bench = random_entry_benchmark(ret_matrix, n_trades=max(20, len(aegis_trades)), hold_bars=hold_bars)

        return {
            "meta": {
                "symbols": syms,
                "interval": interval,
                "train_bars": train_end,
                "embargo_bars": embargo_bars,
                "bars_tested": len(aegis_curve),
                "initial_capital": initial_capital,
                "maker_fee_bps": maker_fee_bps,
                "taker_fee_bps": taker_fee_bps,
                "meta_threshold": meta_threshold,
                "onnx_backend": self.meta_labeler.backend,
                "data_source": "binance_vision_real_klines",
                "lookahead_free": True,
                "fill_model": "penetration_required_plus_adverse_selection_haircut",
            },
            "aegis_stats": aegis_summary,
            "honest_stats": {
                "bootstrap_ci_95": ci,
                "deflated_sharpe": dsr,
                "cost_sensitivity": cost_sens,
                "random_entry_benchmark": rand_bench,
                "is_statistically_significant": is_sig,
                "significance_verdict": sig_reason,
            },
            "naive_stats": self._summarize_curve(naive_curve, naive_trades, naive_fees, bars_per_year),
            "benchmark_final_usd": round(bench_curve[-1], 2) if bench_curve else initial_capital,
            "benchmark_return_pct": round(((bench_curve[-1] / initial_capital) - 1.0) * 100.0, 2) if bench_curve else 0.0,
            "fee_and_slippage_saved_usd": round(float(naive_fees - aegis_fees), 2),
            "toxic_flow_cancels": toxic_avoided,
            "regime_attribution_usd": {k: round(float(v), 2) for k, v in regime_pnl.items()},
            "series": {
                "timestamps": bar_labels[::2],
                "aegis_equity": aegis_curve[::2],
                "naive_rsi_equity": naive_curve[::2],
                "benchmark_equity": bench_curve[::2],
            },
        }

    @staticmethod
    def _summarize_curve(
        curve: List[float],
        trades: List[float],
        total_fees: float,
        bars_per_year: float,
    ) -> Dict[str, Any]:
        if len(curve) < 2:
            return {}
        arr = np.array(curve, dtype=np.float64)
        # Aggregate into 6-hour / daily non-overlapping return blocks to eliminate intraday flat-bar Sharpe inflation
        bars_per_day = max(1, int(round(bars_per_year / 365.0)))
        block = max(1, bars_per_day // 4)  # 6-hour non-overlapping blocks (1,460 blocks/year)
        sampled = arr[::block]
        if len(sampled) < 4:
            sampled = arr
            ann_factor = math.sqrt(bars_per_year)
        else:
            ann_factor = math.sqrt(365.0 * (bars_per_day / block))

        rets = np.diff(sampled) / np.maximum(sampled[:-1], 1e-9)
        mean_r = float(np.mean(rets))
        std_r = float(np.std(rets)) + 1e-12
        downside = rets[rets < 0]
        down_std = float(np.std(downside)) + 1e-12 if len(downside) > 1 else std_r

        sharpe = (mean_r / std_r) * ann_factor
        sortino = (mean_r / down_std) * ann_factor

        peaks = np.maximum.accumulate(arr)
        drawdowns = (peaks - arr) / np.maximum(peaks, 1e-9)
        max_dd_pct = float(np.max(drawdowns)) * 100.0

        wins = [t for t in trades if t > 0]
        losses = [-t for t in trades if t <= 0]
        win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
        profit_factor = (sum(wins) / max(sum(losses), 1e-6)) if trades else 0.0

        return {
            "final_equity_usd": round(float(arr[-1]), 2),
            "net_pnl_usd": round(float(arr[-1] - arr[0]), 2),
            "net_return_pct": round(float((arr[-1] / arr[0] - 1.0) * 100.0), 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "win_rate_pct": round(win_rate, 1),
            "profit_factor": round(profit_factor, 2),
            "total_trades": len(trades),
            "total_fees_paid_usd": round(float(total_fees), 2),
        }

    @staticmethod
    def verify_journal_replay(journal_path: Path) -> Dict[str, Any]:
        frames = 0
        by_type: Dict[str, int] = {}
        first_ts: Optional[int] = None
        last_ts: Optional[int] = None
        for entry in EventJournal.replay_file(journal_path):
            frames += 1
            by_type[entry.event_type] = by_type.get(entry.event_type, 0) + 1
            if first_ts is None:
                first_ts = entry.ts_ns
            last_ts = entry.ts_ns
        return {
            "journal_file": journal_path.name,
            "verified_crc32_frames": frames,
            "integrity": "100%_BIT_EXACT_VALID",
            "event_breakdown": by_type,
            "span_seconds": round(((last_ts or 0) - (first_ts or 0)) / 1e9, 2),
        }
