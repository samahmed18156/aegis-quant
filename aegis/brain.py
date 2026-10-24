from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from aegis.config import EngineConfig, MODELS_DIR
from aegis.journal import MarketStateSlot

# v3.0.1: A model below this cross-validated AUC has NO discriminative power.
# It must never be allowed to approve trades merely because its base rate is high.
MIN_ACCEPTABLE_AUC = 0.52


FEATURE_NAMES = [
    "primary_strength",       # [0] Standardized primary pod forecast strength
    "hurst_exponent",         # [1] H < 0.5 mean-reverting, H > 0.5 trending
    "vol_zscore",             # [2] Parkinson realized vol Z-score
    "spread_bps",             # [3] Live top-of-book bid-ask spread in bps
    "directional_mp_skew",    # [4] Sign-aligned Microprice skew bps (+ = favorable)
    "directional_ofi_z",      # [5] Sign-aligned Cont-Kukanov-Stoikov OFI Z-score
    "directional_cvd_div",    # [6] Sign-aligned Spot vs Perp CVD absorption divergence
    "oi_flush_magnitude",     # [7] Open interest contraction / support score
    "carry_tailwind_apr",     # [8] Net perpetual funding APR tailwind (+ = getting paid)
    "directional_btc_imp",    # [9] BTC 30s lead impulse aligned with trade direction (bps)
    "book_imbalance_aligned", # [10] L5 book depth support aligned with side
    "regime_alignment",       # [11] +1.0 pod matches current market regime, -1.0 mismatch
]


@dataclass
class AlphaSignal:
    signal_id: str
    ts_ns: int
    pod: str
    symbol: str
    side: str                       # "BUY" or "SELL"
    pair_group_id: Optional[str]    # Non-null for market-neutral pairs legs
    regime: str
    expected_edge_bps: float
    stop_distance_bps: float
    target_distance_bps: float
    meta_prob: float = 0.50
    kelly_fraction: float = 0.0
    inference_us: float = 0.0
    rationale: str = ""
    pair_hedge_symbol: Optional[str] = None
    pair_hedge_side: Optional[str] = None
    features: Dict[str, float] = field(default_factory=dict)


class MetaLabelerEngine:
    """
    Pillar 3c: Calibrated ONNX ML Meta-Labeler + Quarter-Kelly Position Sizer.
    Filters primary alpha signals using 12 live microstructure context features.
    Uses ONNX Runtime (<50us C++ inference) with automatic scikit-learn fallback.
    v3.0: FAIL-CLOSED — no real-trained model (or stale model) => backend="UNTRAINED" => shadow-only.
    """

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.onnx_path = models_dir / "meta_labeler.onnx"
        self.meta_path = models_dir / "meta_labeler_meta.json"
        self.backend: str = "UNINITIALIZED"
        self._ort_session = None
        self._input_name: str = "float_input"
        self._sk_model = None
        self.last_inference_us: float = 18.0
        self.avg_inference_us: float = 18.0
        self.validation_auc: float = 0.0
        self.model_data_hash: str = ""
        self.model_data_range: str = ""
        self.model_trained_at: str = ""
        self.model_is_stale: bool = True
        self.model_low_auc: bool = False
        self.model_cv_auc: float = 0.0
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.initialize_or_train()

    def _load_meta_json(self) -> Optional[dict]:
        """Load ONNX metadata from JSON only. Unsafe binary deserialisation is never used."""
        try:
            if self.meta_path.exists():
                return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return None

    def initialize_or_train(self) -> None:
        """
        v3.0: Only loads a pre-trained ONNX model + JSON metadata.
        NEVER trains synthetically at boot. If no valid model exists => UNTRAINED (shadow-only).
        The real training happens offline via train_meta.py (requires internet + local data).
        """
        meta = self._load_meta_json()
        if not meta or not self.onnx_path.exists():
            self.backend = "UNTRAINED"
            self.model_is_stale = True
            self._sk_model = None
            self._ort_session = None
            return

        # Validate metadata freshness
        try:
            import datetime as _dt
            trained_at = _dt.datetime.fromisoformat(meta.get("trained_at", "1970-01-01"))
            stale_days = (_dt.datetime.now() - trained_at).days
            self.model_is_stale = stale_days > self._config().model_stale_after_days
        except Exception:
            self.model_is_stale = True

        self.model_data_hash = meta.get("data_hash", "")
        self.model_data_range = meta.get("data_range", "")
        self.model_trained_at = meta.get("trained_at", "")
        self.validation_auc = float(meta.get("val_auc", 0.0))
        cv_auc = float(((meta.get("cv") or {}).get("mean_auc")) or self.validation_auc)
        self.model_cv_auc = cv_auc
        self.feature_names = meta.get("features", list(FEATURE_NAMES))

        # ---- v3.0.1 QUALITY GATE -------------------------------------------
        # A coin-flip model on a 63%-positive label set outputs ~0.63 and would
        # sail through the 0.60 meta_prob threshold while having zero edge.
        # Refuse such a model outright: no edge => no real orders.
        if cv_auc < MIN_ACCEPTABLE_AUC:
            self.backend = "UNTRAINED_LOW_AUC"
            self.model_is_stale = True
            self.model_low_auc = True
            self._ort_session = None
            self._sk_model = None
            return
        self.model_low_auc = False

        # Load ONNX via onnxruntime (preferred) or sklearn fallback (no pickle!)
        try:
            import onnxruntime as ort  # type: ignore[import-not-found, import-untyped]
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            self._ort_session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._ort_session.get_inputs()[0].name
            self.backend = "ONNX_RUNTIME_CPP"
            _ = self.predict_proba_single(np.zeros(len(self.feature_names), dtype=np.float32))
            return
        except Exception:
            pass

        # sklearn fallback requires the model saved as joblib/onnx — never pickle.
        self.backend = "UNTRAINED"
        self.model_is_stale = True

    def _config(self) -> EngineConfig:
        # Lazy config access for staleness check without circular import at import time.
        from aegis.config import EngineConfig as _EC
        return _EC()

    def predict_proba_single(self, feat_vec: np.ndarray) -> Tuple[float, float]:
        """
        Returns calibrated win probability in [0.05, 0.95].
        If UNTRAINED, returns 0.50 (uninformative) so risk firewall vetoes via meta_prob < threshold.
        """
        x = feat_vec.reshape(1, -1).astype(np.float32)
        t0 = time.perf_counter_ns()
        if self._ort_session is not None:
            try:
                outputs = self._ort_session.run(None, {self._input_name: x})
                prob = float(outputs[1][0][1])
            except Exception:
                prob = 0.50
        elif self._sk_model is not None:
            prob = float(self._sk_model.predict_proba(x)[0, 1])
        else:
            # UNTRAINED / uninformative: risk gate will veto because 0.50 < meta_prob_threshold (0.60)
            prob = 0.50
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        self.last_inference_us = round(elapsed_us, 2)
        self.avg_inference_us = round(0.9 * self.avg_inference_us + 0.1 * elapsed_us, 2)
        return max(0.05, min(0.95, prob)), self.last_inference_us


class EdgeEstimate:
    """Empirical edge for a signal bucket: forward returns with shrunk lower confidence bound.
    v3.0: position sizing uses the lower bound, not the point estimate. Zero/negative edge => no real trade.
    Data is populated offline by train_meta.py / backtester and loaded from JSON at boot.
    """

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.path = models_dir / "edge_table.json"
        self.table: Dict[str, Dict[str, float]] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.exists():
                self.table = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.table = {}

    def lower_bound_edge_bps(self, pod: str, regime: str, side: str, n_prior: int = 0) -> float:
        """Return shrunk lower-confidence edge (bps). Falls back to a conservative tiny value."""
        key = f"{pod}|{regime}|{side}"
        entry = self.table.get(key, {})
        mean = float(entry.get("mean_edge_bps", 0.0))
        std = float(entry.get("std_edge_bps", 0.0))
        n = int(entry.get("n", 0))
        # Wilson-style shrink: with few observations, pull toward zero (fail-closed).
        if n < 30:
            return max(0.0, mean - 2.0 * (std / max(n, 1) ** 0.5) if std > 0 else 0.0)
        se = std / max(n, 1) ** 0.5 if std > 0 else 0.0
        return max(0.0, mean - 1.96 * se)


class HierarchicalBrain:
    """
    Pillar 3: Regime Classifier + 3 Orthogonal Alpha Pods + ONNX Meta-Labeler.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.meta_labeler = MetaLabelerEngine()
        self.edge_estimator = EdgeEstimate()
        self.global_regime: str = "QUIET_RANGE"
        self.regime_counts: Dict[str, int] = {}
        self._signal_seq: int = 0
        self._last_signal_ts: Dict[Tuple[str, str], float] = {}
        self.pod_shadow_mode: Dict[str, bool] = {
            "LIQ_EXHAUSTION": False,
            "CROSS_SECTIONAL_PAIRS": False,
            "FUNDING_CARRY_TILT": False,
        }

    @staticmethod
    def compute_hurst_and_vol(slot: MarketStateSlot) -> Tuple[float, float, float]:
        bars = list(slot.dollar_bars)
        if len(bars) < 24:
            return 0.50, 0.45, 0.0

        closes = np.array([b.close for b in bars], dtype=np.float64)
        highs = np.array([b.high for b in bars], dtype=np.float64)
        lows = np.array([b.low for b in bars], dtype=np.float64)
        closes = np.maximum(closes, 1e-9)
        log_p = np.log(closes)
        rets = np.diff(log_p)
        if len(rets) < 20 or np.std(rets) < 1e-10:
            return 0.50, 0.35, 0.0

        # Multi-lag variance scaling Hurst estimator: std(p_{t+tau} - p_t) ~ tau^H
        lags = [2, 4, 8, 16]
        stds = []
        valid_lags = []
        for lag in lags:
            if len(log_p) > lag + 4:
                diff_lag = log_p[lag:] - log_p[:-lag]
                s = float(np.std(diff_lag))
                if s > 1e-12:
                    stds.append(math.log(s))
                    valid_lags.append(math.log(lag))
        if len(valid_lags) >= 3:
            slope = float(np.polyfit(valid_lags, stds, 1)[0])
            hurst = max(0.18, min(0.84, slope))
        else:
            hurst = 0.50

        # Parkinson High-Low Realized Volatility + Z-score
        hl_sq = np.log(np.maximum(highs, 1e-9) / np.maximum(lows, 1e-9)) ** 2
        parkinson_bar = np.sqrt(np.mean(hl_sq[-20:]) / (4.0 * math.log(2.0)))
        ann_vol = float(parkinson_bar * math.sqrt(288.0 * 365.0))
        baseline_bar = np.sqrt(np.mean(hl_sq) / (4.0 * math.log(2.0)))
        vol_std = float(np.std(np.sqrt(hl_sq / (4.0 * math.log(2.0))))) + 1e-9
        vol_z = float((parkinson_bar - baseline_bar) / vol_std)
        return round(hurst, 4), round(ann_vol, 4), round(max(-3.5, min(4.5, vol_z)), 3)

    @staticmethod
    def update_btc_betas(slots: List[MarketStateSlot]) -> None:
        btc = next((s for s in slots if s.symbol == "BTCUSDT"), None)
        if btc is not None:
            btc.btc_beta = 1.0
        btc_vol = max(btc.realized_vol_annual, 0.28) if (btc and btc.realized_vol_annual > 0.05) else 0.42

        # Build clock-bucketed (10s bins) BTC log-price map so covariance is strictly time-synchronized
        btc_bins: Dict[int, float] = {}
        if btc and len(btc.mid_history) >= 15:
            for ts, px in btc.mid_history:
                if px > 0:
                    btc_bins[int(ts // 10)] = math.log(px)

        sorted_b_keys = sorted(btc_bins.keys())

        for s in slots:
            if s.symbol == "BTCUSDT":
                continue
            alt_vol = s.realized_vol_annual if s.realized_vol_annual > 0.05 else btc_vol * 1.15
            vol_ratio = max(0.32, min(2.35, alt_vol / max(btc_vol, 0.15)))

            emp_beta: Optional[float] = None
            if len(sorted_b_keys) >= 16 and len(s.mid_history) >= 16:
                alt_bins: Dict[int, float] = {}
                for ts, px in s.mid_history:
                    if px > 0:
                        alt_bins[int(ts // 10)] = math.log(px)
                common = [k for k in sorted_b_keys if k in alt_bins]
                if len(common) >= 14:
                    b_seq = np.diff([btc_bins[k] for k in common[-80:]])
                    a_seq = np.diff([alt_bins[k] for k in common[-80:]])
                    vb = float(np.var(b_seq))
                    if vb > 1e-11:
                        cov = float(np.cov(a_seq, b_seq)[0, 1])
                        emp_beta = max(0.25, min(2.50, cov / vb))

            # Blend synchronized return beta with Parkinson volatility ratio so quiet BTC periods
            # still size high-volatility alts (INJ, ARB, SUI) vs low-volatility alts (TRX, BNB) accurately!
            blended = (0.55 * emp_beta + 0.45 * vol_ratio) if emp_beta is not None else (0.82 * vol_ratio)
            s.btc_beta = round(max(0.30, min(2.40, blended)), 3)

    def classify_regimes(self, slots: List[MarketStateSlot]) -> str:
        for s in slots:
            h, ann_vol, vol_z = self.compute_hurst_and_vol(s)
            s.hurst_exponent = h
            s.realized_vol_annual = ann_vol
            s.vol_zscore = vol_z
        self.update_btc_betas(slots)
        counts = {"QUIET_RANGE": 0, "IMPULSE_TREND": 0, "LIQUIDATION_CASCADE": 0, "TOXIC_ILLIQUID": 0}
        for s in slots:

            liq_total = s.liq_long_usd_60s + s.liq_short_usd_60s
            if s.spread_bps > self.config.risk.max_spread_bps or s.feed_latency_ms > self.config.risk.max_feed_staleness_ms:
                s.regime = "TOXIC_ILLIQUID"
            elif liq_total >= 750_000.0 or s.oi_delta_pct <= -3.5:
                s.regime = "LIQUIDATION_CASCADE"
            elif s.hurst_exponent >= 0.545 and s.vol_zscore > 0.15:
                s.regime = "IMPULSE_TREND"
            else:
                s.regime = "QUIET_RANGE"
            counts[s.regime] += 1

        self.regime_counts = counts
        if counts["LIQUIDATION_CASCADE"] >= 1:
            self.global_regime = "LIQUIDATION_CASCADE"
        elif counts["IMPULSE_TREND"] >= max(5, len(slots) // 3):
            self.global_regime = "IMPULSE_TREND"
        else:
            self.global_regime = "QUIET_RANGE"
        return self.global_regime

    @staticmethod
    def _btc_recent_impulse_bps(slots: List[MarketStateSlot], lookback_sec: float = 15.0) -> float:
        btc = next((s for s in slots if s.symbol == "BTCUSDT"), None)
        if not btc or len(btc.mid_history) < 2:
            return 0.0
        now_t, now_px = btc.mid_history[-1]
        ref_px = now_px
        for t, px in reversed(btc.mid_history):
            ref_px = px
            if now_t - t >= lookback_sec:
                break
        return ((now_px - ref_px) / max(ref_px, 1e-9)) * 10_000.0

    def evaluate(
        self,
        slots: List[MarketStateSlot],
        open_symbols: set[str],
        now_s: Optional[float] = None,
        equity_usd: float = 10_000.0,
    ) -> List[AlphaSignal]:
        now = now_s if now_s is not None else time.time()
        self.classify_regimes(slots)
        btc_impulse_bps = self._btc_recent_impulse_bps(slots)
        candidates: List[AlphaSignal] = []

        # Micro-Account Mode (<$400 capital): route anchor hedges to $5-min SOL/XRP instead of $100-min BTC/ETH!
        is_micro = equity_usd < 400.0
        high_min_lot_coins = {"BTCUSDT", "ETHUSDT"} if is_micro else set()
        default_hedge_sym = "SOLUSDT" if is_micro else "BTCUSDT"

        # ------------------------------------------------------------------
        # POD 1: LIQ_EXHAUSTION (OI Flush + Spot CVD Absorption Sniper)
        # ------------------------------------------------------------------
        for s in slots:
            if s.symbol in open_symbols or s.symbol in high_min_lot_coins or s.regime == "TOXIC_ILLIQUID":
                continue
            # Hard regime discipline: NEVER fade persistent trends without forced OI liquidation flush
            if s.regime == "IMPULSE_TREND" and s.oi_delta_pct > -2.5:
                continue
            if now - self._last_signal_ts.get(("LIQ_EXHAUSTION", s.symbol), 0.0) < 180.0:
                continue

            bars = list(s.dollar_bars)
            if len(bars) < 20:
                continue
            vwap_anchor = sum(b.vwap for b in bars[-12:]) / 12.0
            dislocation_bps = ((s.mid_price - vwap_anchor) / max(vwap_anchor, 1e-9)) * 10_000.0
            liq_flush_score = (s.liq_long_usd_60s / 1_000_000.0) + max(0.0, -s.oi_delta_pct * 0.45)
            # Reclaim / Absorption confirmation: never buy mid-waterfall without positive order-flow reclaim
            reclaim_up = bars[-1].close >= bars[-1].open or s.ofi_z > 0.15
            reclaim_dn = bars[-1].close <= bars[-1].open or s.ofi_z < -0.15
            hedge_sym = ("XRPUSDT" if s.symbol == "SOLUSDT" else default_hedge_sym)

            # Long Exhaustion: deep capitulation discount + (OI flush OR Spot CVD + Microprice absorption) + auto hedge
            if dislocation_bps < -52.0 and reclaim_up and (liq_flush_score > 0.8 or (s.cvd_divergence > 0.15 and s.microprice_skew_bps > -0.2)):
                strength = min(3.0, abs(dislocation_bps) / 45.0 + liq_flush_score * 0.35 + max(0.0, s.cvd_divergence))
                edge_bps = min(65.0, max(28.0, abs(dislocation_bps) * 0.50 + liq_flush_score * 4.5))
                sig_p1 = self._score_candidate(
                    pod="LIQ_EXHAUSTION",
                    slot=s,
                    side="BUY",
                    strength=strength,
                    edge_bps=edge_bps,
                    stop_bps=90.0,
                    btc_imp_bps=btc_impulse_bps,
                    regime_align=1.0 if s.regime in ("LIQUIDATION_CASCADE", "QUIET_RANGE") else -1.0,
                    pair_group_id=f"EXH_{int(now)}_{s.symbol[:-4]}" if s.symbol != hedge_sym else None,
                    rationale=(
                        f"Deep Capitulation {dislocation_bps:.1f}bps vs VWAP + Auto-{hedge_sym[:-4]} Hedge | "
                        f"OI {s.oi_delta_pct:+.2f}% | CVD Div {s.cvd_divergence:+.2f}"
                    ),
                )
                if s.symbol != hedge_sym:
                    sig_p1.pair_hedge_symbol = hedge_sym
                    sig_p1.pair_hedge_side = "SELL"
                candidates.append(sig_p1)
            elif dislocation_bps > 52.0 and reclaim_dn and s.regime == "QUIET_RANGE" and s.cvd_divergence < -0.15 and s.microprice_skew_bps < 0.2:
                strength = min(2.8, abs(dislocation_bps) / 48.0 + abs(s.cvd_divergence))
                edge_bps = min(65.0, max(28.0, abs(dislocation_bps) * 0.48))
                sig_p1s = self._score_candidate(
                    pod="LIQ_EXHAUSTION",
                    slot=s,
                    side="SELL",
                    strength=strength,
                    edge_bps=edge_bps,
                    stop_bps=90.0,
                    btc_imp_bps=btc_impulse_bps,
                    regime_align=1.0,
                    pair_group_id=f"EXH_{int(now)}_{s.symbol[:-4]}" if s.symbol != hedge_sym else None,
                    rationale=(
                        f"Exhausted Rip +{dislocation_bps:.1f}bps + Auto-{hedge_sym[:-4]} Hedge | "
                        f"Spot selling div {s.cvd_divergence:+.2f}"
                    ),
                )
                if s.symbol != hedge_sym:
                    sig_p1s.pair_hedge_symbol = hedge_sym
                    sig_p1s.pair_hedge_side = "BUY"
                candidates.append(sig_p1s)

        # ------------------------------------------------------------------
        # POD 2: CROSS_SECTIONAL_PAIRS (Beta-Neutral Leader vs Laggard)
        # ------------------------------------------------------------------
        tradable = [
            s for s in slots
            if s.regime != "TOXIC_ILLIQUID"
            and len(s.dollar_bars) >= 24
            and s.symbol not in open_symbols
            and s.symbol not in high_min_lot_coins
        ]
        if len(tradable) >= 6:
            scored_rs: List[Tuple[float, MarketStateSlot]] = []
            for s in tradable:
                c_now = s.mid_price
                c_ref = s.dollar_bars[-12].close
                mom_bps = ((c_now - c_ref) / max(c_ref, 1e-9)) * 10_000.0
                composite = (
                    0.45 * (mom_bps / max(s.realized_vol_annual * 100.0, 20.0))
                    + 0.30 * s.ofi_z
                    + 0.25 * s.microprice_skew_bps
                    + 0.20 * s.book_imbalance_l5
                )
                scored_rs.append((composite, s))
            scored_rs.sort(key=lambda x: x[0], reverse=True)
            leader_score, leader = scored_rs[0]
            laggard_score, laggard = scored_rs[-1]
            spread_z = leader_score - laggard_score

            beta_ratio_p2 = leader.btc_beta / max(laggard.btc_beta, 0.25)
            vol_band_p2_ok = 0.55 <= beta_ratio_p2 <= 1.85
            pair_key_ok = (
                now - self._last_signal_ts.get(("CROSS_SECTIONAL_PAIRS", leader.symbol), 0.0) > 180.0
                and now - self._last_signal_ts.get(("CROSS_SECTIONAL_PAIRS", laggard.symbol), 0.0) > 180.0
            )
            if spread_z >= 1.35 and pair_key_ok and vol_band_p2_ok:
                pair_id = f"PAIR_{int(now)}_{leader.symbol[:-4]}_{laggard.symbol[:-4]}"
                edge = min(42.0, max(24.0, spread_z * 16.0))
                # Regime-Conditioned Polarity: Follow momentum spread in IMPULSE_TREND, fade stretched spread in QUIET_RANGE
                is_momentum = self.global_regime == "IMPULSE_TREND"
                leader_side = "BUY" if is_momentum else "SELL"
                laggard_side = "SELL" if is_momentum else "BUY"
                # Always submit HIGHER-BETA leg as Primary so Hedge Notional >= Primary Notional >= $12 floor (0.00% Net Beta!)
                if leader.btc_beta >= laggard.btc_beta:
                    prim_slot, prim_side, hdg_slot, hdg_side = leader, leader_side, laggard, laggard_side
                else:
                    prim_slot, prim_side, hdg_slot, hdg_side = laggard, laggard_side, leader, leader_side
                mode_label = "Momentum Spread" if is_momentum else "Mean-Rev Convergence"
                sig_pair = self._score_candidate(
                    pod="CROSS_SECTIONAL_PAIRS",
                    slot=prim_slot,
                    side=prim_side,
                    strength=min(2.8, spread_z),
                    edge_bps=edge,
                    stop_bps=32.0,
                    btc_imp_bps=btc_impulse_bps,
                    regime_align=1.0,
                    pair_group_id=pair_id,
                    rationale=f"Atomic {mode_label}: {prim_side} {prim_slot.symbol} + Auto-Hedge {hdg_side} {hdg_slot.symbol}",
                )
                sig_pair.pair_hedge_symbol = hdg_slot.symbol
                sig_pair.pair_hedge_side = hdg_side
                candidates.append(sig_pair)
                self._last_signal_ts[("CROSS_SECTIONAL_PAIRS", hdg_slot.symbol)] = now

        # ------------------------------------------------------------------
        # POD 3: FUNDING_CARRY_TILT (100% Market-Neutral Carry Spread Pair!)
        # ------------------------------------------------------------------
        # Never buy naked negative-funding falling knives or short positive-OFI runaway rockets!
        # Require BOTH: (1) Non-adverse OFI on BOTH legs, and (2) Matched volatility beta band [0.55x..1.85x]!
        carry_ranked = sorted(tradable, key=lambda x: x.funding_apr_pct)
        if len(carry_ranked) >= 4:
            neg_carry = carry_ranked[0]    # Shorts paying longs (or lowest funding)
            pos_carry = carry_ranked[-1]   # Longs paying shorts (highest funding)
            net_carry_spread_apr = pos_carry.funding_apr_pct - neg_carry.funding_apr_pct
            beta_ratio_carry = neg_carry.btc_beta / max(pos_carry.btc_beta, 0.25)
            vol_band_ok = 0.55 <= beta_ratio_carry <= 1.85
            ofi_exhausted_ok = (neg_carry.ofi_z >= -0.35) and (pos_carry.ofi_z <= 0.35)
            carry_cooldown_ok = (
                now - self._last_signal_ts.get(("FUNDING_CARRY_TILT", neg_carry.symbol), 0.0) > 300.0
                and now - self._last_signal_ts.get(("FUNDING_CARRY_TILT", pos_carry.symbol), 0.0) > 300.0
            )
            if net_carry_spread_apr >= 22.0 and carry_cooldown_ok and ofi_exhausted_ok and vol_band_ok:
                pair_id = f"CARRY_{int(now)}_{neg_carry.symbol[:-4]}_{pos_carry.symbol[:-4]}"
                edge = min(55.0, max(26.0, net_carry_spread_apr * 1.4))
                sig_carry = self._score_candidate(
                    pod="FUNDING_CARRY_TILT",
                    slot=neg_carry,
                    side="BUY",
                    strength=min(2.6, net_carry_spread_apr / 10.0),
                    edge_bps=edge,
                    stop_bps=95.0,
                    btc_imp_bps=btc_impulse_bps,
                    regime_align=1.0 if neg_carry.regime != "TOXIC_ILLIQUID" else -1.0,
                    pair_group_id=pair_id,
                    rationale=(
                        f"Hedged Carry Spread +{net_carry_spread_apr:.1f}% APR: "
                        f"BUY {neg_carry.symbol} ({neg_carry.funding_apr_pct:+.1f}%) / "
                        f"SELL {pos_carry.symbol} ({pos_carry.funding_apr_pct:+.1f}%)"
                    ),
                )
                sig_carry.pair_hedge_symbol = pos_carry.symbol
                sig_carry.pair_hedge_side = "SELL"
                candidates.append(sig_carry)
                self._last_signal_ts[("FUNDING_CARRY_TILT", pos_carry.symbol)] = now

        for sig in candidates:
            self._last_signal_ts[(sig.pod, sig.symbol)] = now

        # Sort highest risk-adjusted expected edge * ONNX meta-probability first
        candidates.sort(key=lambda s: s.expected_edge_bps * s.meta_prob, reverse=True)
        return candidates[:4]

    def _score_candidate(
        self,
        pod: str,
        slot: MarketStateSlot,
        side: str,
        strength: float,
        edge_bps: float,
        stop_bps: float,
        btc_imp_bps: float,
        regime_align: float,
        rationale: str,
        pair_group_id: Optional[str] = None,
    ) -> AlphaSignal:
        sign = 1.0 if side == "BUY" else -1.0
        carry_tailwind = -sign * slot.funding_apr_pct  # Short (+funding) or Long (-funding) = positive tailwind

        feat_vec = np.array(
            [
                strength,
                slot.hurst_exponent,
                slot.vol_zscore,
                slot.spread_bps,
                sign * slot.microprice_skew_bps,
                sign * slot.ofi_z,
                sign * slot.cvd_divergence,
                max(0.0, -slot.oi_delta_pct) + (slot.liq_long_usd_60s + slot.liq_short_usd_60s) / 1_500_000.0,
                carry_tailwind,
                sign * btc_imp_bps,
                sign * slot.book_imbalance_l5,
                regime_align,
            ],
            dtype=np.float32,
        )

        # v3.0: empirical edge lower bound (fail-closed). With no history, halve hard-coded estimate.
        empirical_edge = self.edge_estimator.lower_bound_edge_bps(pod, slot.regime, side)
        if empirical_edge > 0.0:
            effective_edge_bps = min(edge_bps, empirical_edge)
        else:
            effective_edge_bps = edge_bps * 0.5  # conservative prior until real data exists
        prob, inf_us = self.meta_labeler.predict_proba_single(feat_vec)
        payoff_ratio_b = max(0.8, effective_edge_bps / max(stop_bps, 10.0))
        q = 1.0 - prob
        raw_kelly = (prob * payoff_ratio_b - q) / payoff_ratio_b
        pod_weight = self.config.pod_weights.get(pod, 1.0)
        damped_kelly = max(
            0.0,
            min(
                self.config.risk.max_single_position_pct,
                self.config.risk.damped_kelly_fraction * raw_kelly * pod_weight,
            ),
        )

        self._signal_seq += 1
        return AlphaSignal(
            signal_id=f"sig_{self._signal_seq:06d}",
            ts_ns=time.time_ns(),
            pod=pod,
            symbol=slot.symbol,
            side=side,
            pair_group_id=pair_group_id,
            regime=slot.regime,
            expected_edge_bps=round(edge_bps, 2),
            stop_distance_bps=round(stop_bps, 2),
            target_distance_bps=round(edge_bps * 1.15, 2),
            meta_prob=round(prob, 4),
            kelly_fraction=round(damped_kelly, 4),
            inference_us=inf_us,
            rationale=rationale,
            features={k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, feat_vec)},
        )
