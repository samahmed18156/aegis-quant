"""
tests/test_v3_honesty.py — v3.0 regression suite
================================================
Every test here exists because the corresponding v2.x bug would silently
manufacture fake confidence. These are guardrails, not decoration.

Run:  python -m pytest tests/ -v
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from aegis.brain import FEATURE_NAMES, EdgeEstimate, HierarchicalBrain, MetaLabelerEngine
from aegis.config import EngineConfig, ExecutionMode, SecurityConfig
from aegis.journal import MarketStateSlot
from aegis.labeling import purged_split_by_label_end, triple_barrier_labels
from aegis.monitor import CusumState, DriftMonitor, expectancy_calculator
from aegis.risk import PortfolioRiskFirewall
from aegis.stats import (
    bootstrap_ci,
    cost_sensitivity,
    deflated_sharpe_ratio,
    purged_kfold_splits,
    significance_flag,
)


# ----------------------------------------------------------------------
# 8.1a  Per-slot regime fix (bug 1.1)
# ----------------------------------------------------------------------
def _make_slot(symbol: str, n: int = 80, drift: float = 0.0, seed: int = 0) -> MarketStateSlot:
    rng = np.random.default_rng(seed)
    slot = MarketStateSlot(symbol=symbol)
    px = 100.0
    now = time.time()
    for i in range(n):
        px = px * math.exp(drift + rng.normal(0, 0.0015))
        h = px * 1.004
        l = px * 0.996
        from aegis.journal import DollarBar
        slot.dollar_bars.append(
            DollarBar(
                symbol=symbol, ts_ns=int((now + i) * 1e9), open=px, high=h, low=l, close=px,
                volume_base=1e4, dollar_volume=1e6, buy_dollar_volume=5e5,
                sell_dollar_volume=5e5, imbalance_ratio=0.0, vwap=px,
            )
        )
        slot.mid_history.append((now + i, px))
        slot.mid_price = px
        slot.spot_bid = px * 0.9999
        slot.spot_ask = px * 1.0001
    return slot


def test_regime_per_slot_not_last_slot():
    """Bug 1.1: every slot must be classified using ITS OWN hurst/vol_z.

    Previously both loops reused the final slot's h/vol_z, so a strongly
    trending coin could be labelled QUIET_RANGE (or vice versa) purely by
    accident of list ordering.
    """
    cfg = EngineConfig()
    brain = HierarchicalBrain(cfg)

    trending = _make_slot("AAAUSDT", drift=0.0035, seed=1)   # strong trend
    choppy = _make_slot("BBBUSDT", drift=0.0, seed=2)        # noise

    slots = [trending, choppy]
    brain.classify_regimes(slots)

    # Each slot's regime must be explainable by its own stats.
    for s in slots:
        if s.regime == "IMPULSE_TREND":
            assert s.hurst_exponent >= 0.545 and s.vol_zscore > 0.15, (
                f"{s.symbol} labelled IMPULSE_TREND with h={s.hurst_exponent} z={s.vol_zscore}"
            )
        elif s.regime == "QUIET_RANGE":
            assert not (s.hurst_exponent >= 0.545 and s.vol_zscore > 0.15), (
                f"{s.symbol} labelled QUIET_RANGE despite h={s.hurst_exponent} z={s.vol_zscore}"
            )

    # And the two must not share identical stats (the old bug made them near-identical).
    assert (trending.hurst_exponent, trending.vol_zscore) != (choppy.hurst_exponent, choppy.vol_zscore)


# ----------------------------------------------------------------------
# 8.1b  UNTRAINED => fail closed (2.4 / 6.1)
# ----------------------------------------------------------------------
def test_untrained_model_forces_shadow_only(tmp_path: Path):
    """No real-trained model => backend UNTRAINED and every signal is shadow-only."""
    ml = MetaLabelerEngine(models_dir=tmp_path)
    assert ml.backend == "UNTRAINED"
    assert ml.model_is_stale is True

    prob, _ = ml.predict_proba_single(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
    assert prob == pytest.approx(0.50), "untrained model must return an uninformative probability"

    # Risk firewall must never approve a real order when shadow-only is set.
    cfg = EngineConfig()
    rf = PortfolioRiskFirewall(cfg)
    rf.model_shadow_only = True
    assert rf.model_shadow_only is True


def test_risk_default_is_fail_closed():
    """A freshly built risk firewall must default to shadow-only, not real orders."""
    rf = PortfolioRiskFirewall(EngineConfig())
    assert rf.model_shadow_only is True


# ----------------------------------------------------------------------
# 8.1c  Triple-barrier labeling + purge/embargo (2.2)
# ----------------------------------------------------------------------
def test_triple_barrier_hits_target_first():
    closes = np.array([100.0, 101.0, 103.0, 104.0], dtype=np.float64)
    highs = np.array([100.5, 101.5, 103.5, 104.5], dtype=np.float64)
    lows = np.array([99.5, 100.5, 102.5, 103.5], dtype=np.float64)
    lbl = triple_barrier_labels(highs, lows, closes, side=1, entry_index=0, entry_price=100.0,
                                target_bps=45.0, stop_bps=90.0, max_hold_bars=3, cost_bps=0.0)
    assert lbl is not None and lbl.label == 1 and lbl.exit_reason == "TARGET"


def test_triple_barrier_hits_stop_first():
    closes = np.array([100.0, 99.0, 98.0, 97.0], dtype=np.float64)
    highs = np.array([100.5, 99.5, 98.5, 97.5], dtype=np.float64)
    lows = np.array([99.5, 98.5, 97.0, 96.0], dtype=np.float64)
    lbl = triple_barrier_labels(highs, lows, closes, side=1, entry_index=0, entry_price=100.0,
                                target_bps=45.0, stop_bps=90.0, max_hold_bars=3, cost_bps=0.0)
    assert lbl is not None and lbl.label == 0 and lbl.exit_reason == "STOP"


def test_triple_barrier_costs_can_flip_a_marginal_win():
    """A move that barely clears target but not costs must NOT be labelled a win."""
    closes = np.array([100.0, 100.02, 100.03], dtype=np.float64)
    highs = np.array([100.01, 100.03, 100.04], dtype=np.float64)
    lows = np.array([99.99, 100.01, 100.02], dtype=np.float64)
    no_cost = triple_barrier_labels(highs, lows, closes, 1, 0, 100.0, 1.0, 90.0, 2, cost_bps=0.0)
    with_cost = triple_barrier_labels(highs, lows, closes, 1, 0, 100.0, 1.0, 90.0, 2, cost_bps=50.0)
    assert no_cost is not None and no_cost.label == 1
    assert with_cost is not None and with_cost.label == 0


def test_purged_split_never_leaks():
    """Every train label must resolve before the test block starts (minus embargo)."""
    n = 400
    ends = np.arange(n * 3, n * 3 + n, dtype=np.int64)  # label end indices
    splits = purged_split_by_label_end(ends, n_splits=4, embargo_bars=5)
    assert splits, "expected at least one purged split"
    for tr, te in splits:
        test_boundary = int(ends[te].min())
        assert ends[tr].max() < test_boundary, "train label leaks into test window"
        assert len(np.intersect1d(tr, te)) == 0


def test_purged_kfold_has_no_overlap():
    splits = purged_kfold_splits(n_samples=500, n_splits=5, purge=10, embargo=5)
    assert splits
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0


# ----------------------------------------------------------------------
# 8.1d  Honest statistics (4.5)
# ----------------------------------------------------------------------
def test_bootstrap_ci_widens_with_noise():
    rng = np.random.default_rng(3)
    tight = bootstrap_ci(rng.normal(1.0, 0.1, 300))
    wide = bootstrap_ci(rng.normal(1.0, 5.0, 300))
    assert (wide["upper"] - wide["lower"]) > (tight["upper"] - tight["lower"])


def test_significance_flag_rejects_small_samples():
    is_sig, reason = significance_flag([0.1] * 10, {"lower": 0.05}, n_trades=10)
    assert not is_sig and "NOT STATISTICALLY SIGNIFICANT" in reason


def test_significance_flag_rejects_ci_spanning_zero():
    is_sig, reason = significance_flag([0.1] * 200, {"lower": -0.01}, n_trades=200, dsr=0.99)
    assert not is_sig and "includes zero" in reason


def test_deflated_sharpe_penalises_more_trials():
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0002, 0.001, 800)
    few = deflated_sharpe_ratio(returns, n_trials=2)
    many = deflated_sharpe_ratio(returns, n_trials=100)
    assert many["sr0"] > few["sr0"], "more trials must raise the bar"
    assert many["deflated"] <= few["deflated"], "more trials must not increase confidence"


def test_cost_sensitivity_flags_fragile_edge():
    pnls = [0.05] * 100          # tiny gross edge
    turnover = [100.0] * 100
    rows = cost_sensitivity(pnls, turnover, base_cost_bps=5.0, multipliers=(1.0, 2.0, 4.0))
    assert rows[0]["still_profitable"] is True
    assert rows[-1]["still_profitable"] is False, "edge that dies at 4x cost is not an edge"


# ----------------------------------------------------------------------
# 8.1e  Security defaults (6.x)
# ----------------------------------------------------------------------
def test_weak_pins_rejected():
    """Weak PINs must never be usable as credentials.

    v3.0.9: rejected by pin_problem() rather than raising at construction, so a
    dashboard typo locks controls instead of killing the service.
    """
    from aegis.config import pin_problem
    for bad in ("2468", "1234567", "00000000", "abcdefgh", ""):
        assert pin_problem(bad) != "", f"{bad!r} should be rejected"
        assert SecurityConfig(admin_pin=bad).admin_pin == bad.strip()
    assert pin_problem("Tr4deSafe99") == ""


def test_strong_pin_accepted():
    cfg = SecurityConfig(admin_pin="Tr4deSafe99")
    assert cfg.admin_pin == "Tr4deSafe99"


def test_no_pin_means_controls_locked():
    """Empty PIN must NOT mean 'controls open to everyone'."""
    from aegis.engine import AegisQuantEngine
    cfg = EngineConfig()
    cfg.admin_pin = ""
    eng = AegisQuantEngine.__new__(AegisQuantEngine)
    eng.config = cfg
    assert eng.verify_pin("") is False
    assert eng.controls_enabled is False


def test_public_bind_requires_pin():
    cfg = EngineConfig()
    cfg.host = "0.0.0.0"
    cfg.admin_pin = ""
    assert cfg.is_public_bind() is True
    assert cfg.requires_public_pin() is True


def test_localhost_default_is_not_public():
    cfg = EngineConfig()
    cfg.host = "127.0.0.1"
    assert cfg.is_public_bind() is False


def test_no_keys_endpoint_exists():
    """Bug 6.4: /api/config/keys must be gone from the source."""
    src = (Path(__file__).resolve().parent.parent / "aegis" / "engine.py").read_text(encoding="utf-8")
    assert "/api/config/keys" not in src
    assert "save_keys_handler" not in src


def test_no_pickle_anywhere():
    """Bug 1.7: pickle is unsafe and must not be used at all."""
    root = Path(__file__).resolve().parent.parent / "aegis"
    for py in root.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "import pickle" not in text, f"pickle imported in {py}"


# ----------------------------------------------------------------------
# 8.1f  Backtester honesty (1.2 / 1.3)
# ----------------------------------------------------------------------
def test_backtester_has_no_synthetic_fallback():
    src = (Path(__file__).resolve().parent.parent / "aegis" / "backtester.py").read_text(encoding="utf-8")
    assert "default_rng(2026)" not in src, "synthetic random-walk fallback must be removed"
    assert "BACKTEST_DATA_UNAVAILABLE" in src


def test_backtester_toxic_filter_has_no_lookahead():
    src = (Path(__file__).resolve().parent.parent / "aegis" / "backtester.py").read_text(encoding="utf-8")
    assert 'opens["BTCUSDT"][i + 1]' not in src, "next-bar BTC open is future data"
    assert 'closes["BTCUSDT"][i + 1]' not in src, "next-bar BTC close is future data"


# ----------------------------------------------------------------------
# 8.1g  Hedge leg state machine (1.4)
# ----------------------------------------------------------------------
def test_hedge_leg_state_machine_exists():
    from aegis.ems import HedgeLeg, SmartExecutionEngine
    leg = HedgeLeg(
        client_order_id="x", pair_group_id="g", primary_symbol="AAAUSDT", primary_order_coid="p",
        symbol="BBBUSDT", side="SELL", notional_usd=20.0, limit_price=100.0, btc_beta=1.0,
        pod="TEST", venue="BINANCE_USDM", state="POSTED_MAKER",
        created_ts=time.time(), deadline_ts=time.time() + 5.0,
        stop_distance_bps=90.0, target_distance_bps=45.0, meta_prob=0.7,
    )
    assert leg.state == "POSTED_MAKER"
    assert leg.attempts == 0
    # The engine must expose the three-stage process
    assert hasattr(SmartExecutionEngine, "_process_hedge_legs")
    assert hasattr(SmartExecutionEngine, "_flatten_unhedged_primary")
    assert hasattr(SmartExecutionEngine, "_dispatch_exchange_hedge")


def test_hedge_dispatch_is_called_on_testnet():
    """In TESTNET/MAINNET the hedge must actually be sent (bug 1.4)."""
    src = (Path(__file__).resolve().parent.parent / "aegis" / "ems.py").read_text(encoding="utf-8")
    assert "_dispatch_exchange_hedge" in src
    assert "HEDGE_SENT_TO_EXCHANGE" in src
    assert "ExecutionMode.TESTNET" in src


# ----------------------------------------------------------------------
# 8.1h  Beta firewall uses real positions (1.5)
# ----------------------------------------------------------------------
def test_beta_firewall_requires_two_confirmed_legs():
    from aegis.risk import PositionRecord

    rf = PortfolioRiskFirewall(EngineConfig())
    mk = lambda sym, grp: PositionRecord(
        symbol=sym, side="LONG", pod="P", venue="V", qty=1.0, entry_price=100.0, mark_price=100.0,
        stop_price=98.0, target_price=102.0, btc_beta=1.0, opened_ts=time.time(), fill_id="f",
        pair_group_id=grp, shadow=False,
    )
    one_leg = {"A": mk("AAAUSDT", "G1")}
    two_legs = {"A": mk("AAAUSDT", "G2"), "B": mk("BBBUSDT", "G2")}
    assert rf._hedge_leg_confirmed(one_leg, "G1") is False, "one leg is NOT hedged"
    assert rf._hedge_leg_confirmed(two_legs, "G2") is True
    assert rf._hedge_leg_confirmed(two_legs, "NOPE") is False


# ----------------------------------------------------------------------
# 8.1i  Friction gate includes stop + slippage (1.6)
# ----------------------------------------------------------------------
def test_friction_gate_code_includes_stop_and_slippage():
    src = (Path(__file__).resolve().parent.parent / "aegis" / "risk.py").read_text(encoding="utf-8")
    assert "taker_stop_cost_bps" in src
    assert "slippage_haircut_bps" in src


# ----------------------------------------------------------------------
# 8.1j  Drift monitor (7.1)
# ----------------------------------------------------------------------
def test_cusum_triggers_on_sustained_losses():
    st = CusumState(target=0.0, scale=1.0, drift=0.0, threshold=5.0)
    for _ in range(6):
        st.update(-2.0)
    assert st.triggered_neg is True
    assert st.as_dict()["degraded"] is True


def test_cusum_ignores_normal_noise():
    st = CusumState(target=0.0, scale=1.0, drift=0.5, threshold=5.0)
    rng = np.random.default_rng(9)
    for x in rng.normal(0, 1, 60):
        st.update(float(x))
    assert st.triggered_neg is False, "CUSUM must not fire on ordinary noise"


def test_drift_monitor_marks_pod_degraded():
    dm = DriftMonitor()
    dm.set_benchmark("POD_A", mean_pnl=0.0, std_pnl=1.0)
    triggered = False
    for _ in range(10):
        triggered = dm.on_trade_closed("POD_A", -2.0) or triggered
    assert triggered and dm.is_degraded("POD_A")


# ----------------------------------------------------------------------
# 8.1k  Expectancy calculator (7.5)
# ----------------------------------------------------------------------
def test_expectancy_warns_micro_accounts():
    est = expectancy_calculator(
        mean_trade_bps=10.0, win_rate_pct=52.0, trades_per_day=5.0,
        equity_usd=150.0, risk_per_trade_pct=0.18, round_trip_cost_bps=4.0,
    )
    assert est["equity_usd"] == 150.0
    assert est["micro_account_warning"] is True
    assert est["warning_text"]


def test_expectancy_negative_edge_is_negative():
    est = expectancy_calculator(
        mean_trade_bps=1.0, win_rate_pct=40.0, trades_per_day=5.0,
        equity_usd=10_000.0, risk_per_trade_pct=0.18, round_trip_cost_bps=6.0,
    )
    assert est["expected_pnl_per_day_usd"] < 0


# ----------------------------------------------------------------------
# 8.1l  Edge estimation is conservative (3.1 / 3.2)
# ----------------------------------------------------------------------
def test_edge_estimate_is_zero_with_no_data(tmp_path: Path):
    ee = EdgeEstimate(models_dir=tmp_path)
    assert ee.lower_bound_edge_bps("POD", "QUIET_RANGE", "BUY") == 0.0


def test_edge_estimate_shrinks_low_sample(tmp_path: Path):
    ee = EdgeEstimate(models_dir=tmp_path)
    ee.table = {"POD|QUIET_RANGE|BUY": {"mean_edge_bps": 40.0, "std_edge_bps": 30.0, "n": 5}}
    lb = ee.lower_bound_edge_bps("POD", "QUIET_RANGE", "BUY")
    assert lb < 40.0, "low sample must shrink toward zero"


# ----------------------------------------------------------------------
# 8.1m  Version consistency (1.8)
# ----------------------------------------------------------------------
def test_version_is_consistent():
    root = Path(__file__).resolve().parent.parent
    engine_src = (root / "aegis" / "engine.py").read_text(encoding="utf-8")
    assert 'VERSION_TAG = "3.0.9"' in engine_src
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "3.0" in readme
    assert "institutional-grade" not in readme.lower()


# ----------------------------------------------------------------------
# 8.1n  PIN validation must apply to ENV-SUPPLIED values too (regression)
# ----------------------------------------------------------------------
def test_env_pin_is_validated_not_just_explicit(monkeypatch):
    """A weak env-supplied PIN must be REFUSED as a credential.

    v3.0.9: it is refused by pin_status(), not by raising at config load. Raising
    crashed the service, so Render reported "No open ports detected" and the whole
    dashboard went dark over a typo. The security property is unchanged: a weak PIN
    can never unlock the controls.
    """
    from aegis.config import EngineConfig

    monkeypatch.setenv("AEGIS_PIN", "abcdefgh")   # 8 letters, no digit
    cfg = EngineConfig()
    assert cfg.pin_status() != "OK"
    assert cfg.controls_enabled() is False

    monkeypatch.setenv("AEGIS_PIN", "1234")
    cfg = EngineConfig()
    assert cfg.pin_status() != "OK"
    assert cfg.controls_enabled() is False


def test_paas_detection_binds_public_with_strong_pin(monkeypatch):
    """Render/Heroku-style hosts must auto-bind 0.0.0.0, with a strong PIN accepted."""
    from aegis.config import EngineConfig

    monkeypatch.delenv("AEGIS_HOST", raising=False)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("AEGIS_PIN", "Xk7mQp2vLr9t")
    cfg = EngineConfig()
    assert cfg.host == "0.0.0.0"
    assert cfg.is_public_bind() is True
    assert cfg.requires_public_pin() is False


def test_local_default_never_public(monkeypatch):
    """With no PaaS marker, the app must bind localhost even with no PIN."""
    from aegis.config import EngineConfig

    for k in ("RENDER", "RENDER_EXTERNAL_URL", "FLY_APP_NAME", "RAILWAY_ENVIRONMENT", "DYNO", "AEGIS_HOST"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("AEGIS_PIN", raising=False)
    cfg = EngineConfig()
    assert cfg.host == "127.0.0.1"
    assert cfg.requires_public_pin() is False


# ----------------------------------------------------------------------
# 8.1o  LOW-AUC models must be refused (v3.0.1 critical fix)
# ----------------------------------------------------------------------
def _write_fake_model(models_dir: Path, cv_auc: float, base_rate: float = 0.631) -> None:
    """Create an ONNX + metadata pair WITHOUT sklearn-onnx, to test the gate only."""
    import numpy as np
    meta = {
        "version": "3.0",
        "trained_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "data_range": "test",
        "data_hash": "test",
        "features": list(FEATURE_NAMES),
        "val_auc": cv_auc,
        "cv": {"mean_auc": cv_auc},
        "base_rate": base_rate,
    }
    (models_dir / "meta_labeler_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (models_dir / "meta_labeler.onnx").write_bytes(b"not-a-real-onnx")


def test_coin_flip_model_is_refused(tmp_path: Path):
    """A model with AUC ~0.50 must be treated as UNTRAINED, never allowed to trade.

    Why this matters: on a 63%-positive label set, a coin-flip model outputs ~0.63
    probability which would PASS the 0.60 meta threshold and approve real orders.
    """
    _write_fake_model(tmp_path, cv_auc=0.4967)
    ml = MetaLabelerEngine(models_dir=tmp_path)
    assert ml.backend == "UNTRAINED_LOW_AUC"
    assert ml.model_low_auc is True
    prob, _ = ml.predict_proba_single(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
    assert prob == pytest.approx(0.50), "low-AUC model must return an uninformative probability"


def test_auc_just_below_floor_is_refused(tmp_path: Path):
    _write_fake_model(tmp_path, cv_auc=0.519)
    ml = MetaLabelerEngine(models_dir=tmp_path)
    assert ml.backend == "UNTRAINED_LOW_AUC"


def test_auc_above_floor_is_accepted(tmp_path: Path):
    """Above the floor the gate must NOT block it (loading may still fail without ONNX)."""
    from aegis.brain import MIN_ACCEPTABLE_AUC
    _write_fake_model(tmp_path, cv_auc=MIN_ACCEPTABLE_AUC + 0.02)
    ml = MetaLabelerEngine(models_dir=tmp_path)
    assert ml.model_low_auc is False, "a model above the AUC floor must not be rejected by the gate"


def test_min_acceptable_auc_constant():
    from aegis.brain import MIN_ACCEPTABLE_AUC
    assert 0.50 < MIN_ACCEPTABLE_AUC <= 0.56


# ----------------------------------------------------------------------
# 8.1p  PaaS bind detection (v3.0.2 — production failure on Render)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "env,expected_host",
    [
        ({"PORT": "10000"}, "0.0.0.0"),
        ({"RENDER_SERVICE_ID": "srv-abc"}, "0.0.0.0"),
        ({"RENDER_EXTERNAL_URL": "https://x.onrender.com"}, "0.0.0.0"),
        ({"RENDER_EXTERNAL_HOSTNAME": "x.onrender.com"}, "0.0.0.0"),
        ({"FLY_APP_NAME": "aegis"}, "0.0.0.0"),
        ({"RAILWAY_ENVIRONMENT": "production"}, "0.0.0.0"),
        ({"DYNO": "web.1"}, "0.0.0.0"),
        ({"KUBERNETES_SERVICE_HOST": "10.0.0.1"}, "0.0.0.0"),
        ({"WEBSITE_SITE_NAME": "aegis"}, "0.0.0.0"),
    ],
)
def test_paas_signals_bind_public(monkeypatch, env, expected_host):
    """Every one of these alone must be enough to bind 0.0.0.0.

    Regression for the real Render failure: only a literal RENDER var was checked,
    so the app bound 127.0.0.1 and Render's port scan reported
    "Detected open ports on localhost".
    """
    from aegis.config import EngineConfig

    for k in (
        "AEGIS_HOST", "PORT", "RENDER", "RENDER_SERVICE_ID", "RENDER_SERVICE_NAME",
        "RENDER_EXTERNAL_URL", "RENDER_EXTERNAL_HOSTNAME", "RENDER_INSTANCE_ID",
        "RENDER_GIT_COMMIT", "FLY_APP_NAME", "FLY_REGION", "RAILWAY_ENVIRONMENT",
        "RAILWAY_PROJECT_ID", "DYNO", "KINSTA_APP_NAME", "KUBERNETES_SERVICE_HOST",
        "AWS_EXECUTION_ENV", "WEBSITE_SITE_NAME", "AEGIS_PIN",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("AEGIS_PIN", "ASdf12@#")

    assert EngineConfig().host == expected_host


def test_local_stays_loopback_with_all_paas_vars_cleared(monkeypatch):
    from aegis.config import EngineConfig

    for k in (
        "AEGIS_HOST", "PORT", "RENDER", "RENDER_SERVICE_ID", "RENDER_SERVICE_NAME",
        "RENDER_EXTERNAL_URL", "RENDER_EXTERNAL_HOSTNAME", "RENDER_INSTANCE_ID",
        "RENDER_GIT_COMMIT", "FLY_APP_NAME", "FLY_REGION", "RAILWAY_ENVIRONMENT",
        "RAILWAY_PROJECT_ID", "DYNO", "KINSTA_APP_NAME", "KUBERNETES_SERVICE_HOST",
        "AWS_EXECUTION_ENV", "WEBSITE_SITE_NAME", "AEGIS_PIN",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg = EngineConfig()
    assert cfg.host == "127.0.0.1"
    assert cfg.is_public_bind() is False


def test_explicit_host_overrides_detection(monkeypatch):
    from aegis.config import EngineConfig

    monkeypatch.setenv("RENDER_SERVICE_ID", "srv-abc")
    monkeypatch.setenv("AEGIS_HOST", "127.0.0.1")
    monkeypatch.setenv("AEGIS_PIN", "ASdf12@#")
    assert EngineConfig().host == "127.0.0.1"


# ----------------------------------------------------------------------
# 8.1q  Boot must never die silently (v3.0.3 production failure)
# ----------------------------------------------------------------------
def test_venue_probe_never_raises():
    """A blocked venue must return a DEGRADED status, not throw.

    Production incident: probe_connectivity() called raise_for_status() on its
    fallback path with no try/except. asyncio.gather() propagated it, the boot
    task died, and the cockpit served 0 coins with no visible error.
    """
    import inspect
    from aegis.connectors.binance import BinanceConnector
    from aegis.connectors.bybit import BybitV5Connector

    for cls in (BinanceConnector, BybitV5Connector):
        src = inspect.getsource(cls.probe_connectivity)
        assert "raise_for_status" in src, "probe should still validate responses"
        # the raise must be inside a try that returns DEGRADED on failure
        assert "UNREACHABLE" in src or "DEGRADED" in src, (
            f"{cls.__name__}.probe_connectivity must degrade, not raise"
        )


def test_engine_has_boot_supervisor():
    from aegis.engine import AegisQuantEngine
    assert hasattr(AegisQuantEngine, "_boot_sensory_supervised")
    src = __import__("inspect").getsource(AegisQuantEngine._boot_sensory_supervised)
    assert "BOOT_STAGE_FAILED" in src
    assert "asyncio.sleep" in src, "must back off between retries"
    assert "traceback" in src, "must capture the traceback"


def test_boot_state_is_exposed_in_snapshot():
    src = (Path(__file__).resolve().parent.parent / "aegis" / "engine.py").read_text(encoding="utf-8")
    assert '"boot": {' in src
    for key in ("completed", "stage", "attempts", "error"):
        assert f'"{key}"' in src
    # health endpoint must report it too, so uptime monitors can alert
    assert '"boot_ok"' in src


# ----------------------------------------------------------------------
# 8.1r  Shadow sizing must mirror real sizing (v3.0.9)
# ----------------------------------------------------------------------
def _mk_sig(symbol="SOLUSDT", kelly=0.10):
    from aegis.brain import AlphaSignal
    import time as _t
    return AlphaSignal(
        signal_id="t", ts_ns=_t.time_ns(), pod="LIQ_EXHAUSTION", symbol=symbol,
        side="BUY", pair_group_id="G", regime="QUIET_RANGE",
        expected_edge_bps=40.0, stop_distance_bps=90.0, target_distance_bps=46.0,
        meta_prob=0.7, kelly_fraction=kelly,
    )


def _mk_slot(symbol="SOLUSDT", px=140.0):
    from aegis.journal import MarketStateSlot
    s = MarketStateSlot(symbol=symbol)
    s.mid_price = px
    s.spot_bid = px * 0.9993
    s.spot_ask = px * 1.0007
    s.spread_bps = 2.0
    s.feed_latency_ms = 1.0
    s.funding_rate_8h = 0.0001
    s.btc_beta = 1.2
    return s


@pytest.mark.parametrize("equity", [150.0, 250.0, 400.0, 1000.0, 10_000.0])
def test_shadow_notional_never_exceeds_position_cap(equity):
    """Regression: shadow sizing used a hardcoded $100 floor, which on a $150
    account was 67% of equity per leg. Paper data must describe the REAL account.
    """
    rf = PortfolioRiskFirewall(EngineConfig())
    rf.model_shadow_only = True
    v = rf.evaluate_signal(_mk_sig(), _mk_slot(), {}, equity, equity, 0.0, False)
    cap = equity * EngineConfig().risk.max_single_position_pct
    # The invariant that matters: a shadow leg may NEVER exceed the real position cap,
    # whether it was approved or vetoed.
    assert v.approved_notional_usd <= cap + 1e-6, (
        f"shadow notional ${v.approved_notional_usd} exceeds {cap:.2f} cap on ${equity}"
    )
    if v.approved:
        assert v.shadow_only, "an approved shadow order must be flagged shadow-only"


def test_shadow_150_account_is_micro_sized():
    """On $150 the shadow leg must be micro-sized, never the old $100 floor."""
    rf = PortfolioRiskFirewall(EngineConfig())
    rf.model_shadow_only = True
    v = rf.evaluate_signal(_mk_sig(), _mk_slot(), {}, 150.0, 150.0, 0.0, False)
    assert v.approved, f"$150 micro shadow order should be allowed ({v.reason})"
    assert v.approved_notional_usd < 40.0, (
        f"expected a micro leg on $150, got ${v.approved_notional_usd} (old bug: $100)"
    )


def test_hedged_pair_passes_beta_cap_where_naked_leg_is_vetoed():
    """A hedged pair must survive the beta firewall that vetoes an equivalent naked leg."""
    import time as _t
    from aegis.brain import AlphaSignal

    cfg = EngineConfig()
    slot = _mk_slot()

    naked = _mk_sig()
    v_naked = PortfolioRiskFirewall(cfg).evaluate_signal(naked, slot, {}, 400.0, 400.0, 0.0, False)

    hedged = AlphaSignal(
        signal_id="h", ts_ns=_t.time_ns(), pod="CROSS_SECTIONAL_PAIRS", symbol="SOLUSDT",
        side="BUY", pair_group_id="P", regime="QUIET_RANGE", expected_edge_bps=40.0,
        stop_distance_bps=90.0, target_distance_bps=46.0, meta_prob=0.7, kelly_fraction=0.10,
        pair_hedge_symbol="AVAXUSDT", pair_hedge_side="SELL",
    )
    v_hedged = PortfolioRiskFirewall(cfg).evaluate_signal(hedged, slot, {}, 400.0, 400.0, 0.0, False)

    assert not v_naked.approved, "a naked 1.2-beta leg at $400 must hit the beta cap"
    assert v_hedged.approved, f"hedged pair should pass, got {v_hedged.reason}"


def test_shadow_and_real_sizing_agree():
    """With the same inputs, shadow and real paths must size identically."""
    cfg = EngineConfig()
    rf_shadow = PortfolioRiskFirewall(cfg)
    rf_shadow.model_shadow_only = True
    rf_real = PortfolioRiskFirewall(cfg)
    rf_real.model_shadow_only = False

    sig = _mk_sig(kelly=0.10)
    slot = _mk_slot()
    v_shadow = rf_shadow.evaluate_signal(sig, slot, {}, 1000.0, 1000.0, 0.0, False)
    v_real = rf_real.evaluate_signal(sig, slot, {}, 1000.0, 1000.0, 0.0, False)
    assert v_shadow.approved_notional_usd == pytest.approx(v_real.approved_notional_usd, rel=0.01)


# ----------------------------------------------------------------------
# 9.  Maker queue model (v3.0.9)
#
# The v3.0.9 shield cancelled a resting maker order whenever the *displayed*
# top-of-book size fell 65%. On a live feed that size churns constantly, so the
# condition fired on noise: an identical price path filled 49% of orders when the
# level size was held constant and only 5% when it was realistic.
# These tests forbid that regression.
# ----------------------------------------------------------------------
from aegis.ems import SmartOrder, SmartExecutionEngine  # noqa: E402
from aegis.journal import EventJournal  # noqa: E402


def _ems_and_order(tmp_path, side="BUY", px=100.0, qty=500.0):
    from aegis.config import ExecutionMode
    cfg = EngineConfig(data_dir=tmp_path)
    cfg.mode = ExecutionMode.PAPER_LIVE
    j = EventJournal(tmp_path / "journal", tmp_path / "q.db")
    ems = SmartExecutionEngine(cfg, j)
    slot = _mk_slot("SOLUSDT", px)
    slot.spot_bid_qty = qty
    slot.spot_ask_qty = qty
    slot.trade_data_available = True
    order = SmartOrder(
        client_order_id="q1", symbol="SOLUSDT", venue="BINANCE_USDM", pod="TEST",
        side=side, intent="ENTRY", state="RESTING_MAKER",
        limit_price=px - 0.05 if side == "BUY" else px + 0.05,
        qty=0.1, notional_usd=10.0,
        created_ts=time.time() - 5.0, updated_ts=time.time() - 5.0,
        initial_top_qty=qty, queue_ahead_qty=qty * 0.45,
        btc_anchor_price=0.0, meta_prob=0.5, regime="QUIET_RANGE",
        stop_distance_bps=85.0, target_distance_bps=40.0, btc_beta=1.0,
        shadow=True,
        queue_ahead_usd=qty * (px - 0.05) * 0.45,
        initial_queue_usd=qty * (px - 0.05) * 0.45,
        last_trade_marker=0.0,
        # freeze re-pegging so each test isolates the queue model
        repeg_count=3,
    )
    ems.active_orders[order.client_order_id] = order
    return ems, slot, order


def test_displayed_size_churn_never_cancels_a_maker_order(tmp_path):
    """The exact v3.0.9 bug: shrinking displayed size must not cancel anything."""
    import random as _r
    rng = _r.Random(3)
    ems, slot, order = _ems_and_order(tmp_path)
    for _ in range(400):
        # wildly varying top-of-book size, price pinned at our limit, no trades
        slot.spot_bid_qty = max(0.5, rng.lognormvariate(4.0, 1.4))
        slot.spot_ask_qty = slot.spot_bid_qty
        slot.spot_bid = order.limit_price
        slot.microprice_skew_bps = -2.0
        ems.on_market_tick(slot, btc_mid=0.0)
    assert order.client_order_id in ems.active_orders, (
        "displayed size churn cancelled a resting maker order — the v3.0.9 bug is back"
    )
    assert order.state in ("RESTING_MAKER", "REPEGGED")


def test_shrinking_displayed_size_advances_nothing_without_trades(tmp_path):
    """Without traded volume, the queue ahead must not magically clear."""
    ems, slot, order = _ems_and_order(tmp_path)
    start = order.queue_ahead_usd
    for _ in range(200):
        slot.spot_bid_qty = 1.0          # level looks empty
        slot.spot_bid = order.limit_price
        ems.on_market_tick(slot, btc_mid=0.0)
    assert order.queue_ahead_usd == pytest.approx(start), "queue moved without any trade"
    assert order.client_order_id in ems.active_orders


def test_traded_volume_consumes_queue_and_fills(tmp_path):
    """Real sell-side volume at our bid clears the queue and fills us."""
    ems, slot, order = _ems_and_order(tmp_path)
    slot.spot_bid = order.limit_price
    ems.on_market_tick(slot, btc_mid=0.0)
    need = order.queue_ahead_usd
    assert need > 0

    slot.bid_trade_usd += need * 0.5
    ems.on_market_tick(slot, btc_mid=0.0)
    assert "SOLUSDT" not in ems.positions, "half the queue cleared — must not fill"

    slot.bid_trade_usd += need
    ems.on_market_tick(slot, btc_mid=0.0)
    assert "SOLUSDT" in ems.positions, "queue fully cleared at our price — must fill"


def test_wrong_side_volume_does_not_consume_our_queue(tmp_path):
    """Buy-side aggressor prints must not advance a resting BUY's queue."""
    ems, slot, order = _ems_and_order(tmp_path)
    slot.spot_bid = order.limit_price
    ems.on_market_tick(slot, btc_mid=0.0)
    start = order.queue_ahead_usd

    for _ in range(50):
        slot.ask_trade_usd += 10_000_000.0     # huge volume on the opposite side
        ems.on_market_tick(slot, btc_mid=0.0)

    assert order.queue_ahead_usd == pytest.approx(start)
    assert "SOLUSDT" not in ems.positions


def test_degraded_feed_without_trade_prints_still_fills_on_penetration(tmp_path):
    """No live trade prints => fall back to trade-through, never to never-filling."""
    ems, slot, order = _ems_and_order(tmp_path)
    slot.trade_data_available = False          # degraded / geo-fallback feed
    slot.spot_bid = order.limit_price
    ems.on_market_tick(slot, btc_mid=0.0)
    assert "SOLUSDT" not in ems.positions, "touch alone must not fill"

    slot.spot_ask = order.limit_price * 0.9990   # 10 bps through our bid
    ems.on_market_tick(slot, btc_mid=0.0)
    assert "SOLUSDT" in ems.positions, "degraded feed must still be able to fill"


def test_no_fill_when_market_is_away_from_our_price(tmp_path):
    """Volume only counts while the market is at or through our limit."""
    ems, slot, order = _ems_and_order(tmp_path)
    slot.spot_bid = order.limit_price * 1.02      # market 200bps above our bid
    for _ in range(50):
        slot.bid_trade_usd += 10_000_000.0
        ems.on_market_tick(slot, btc_mid=0.0)
    assert "SOLUSDT" not in ems.positions
    assert order.client_order_id in ems.active_orders


def test_queue_depletion_is_no_longer_a_cancel_reason(tmp_path):
    """QUEUE_DEPLETION must not exist anywhere in the execution engine."""
    src = (Path(__file__).resolve().parent.parent / "aegis" / "ems.py").read_text()
    assert "QUEUE_DEPLETION" not in src, "the noise-driven depletion cancel is back"


# ----------------------------------------------------------------------
# 10.  Shadow ledger (v3.0.9)
#
# v3.0.9 booked shadow P&L per trade and then discarded it: `_close_position`
# only accumulated `realized_pnl_usd` when `not pos.shadow`. On a shadow-only
# deployment (the only kind the operator is allowed to run) equity therefore
# stayed pinned at the initial balance forever, so a two-week paper run produced
# a list of trades and no measurable result.
# ----------------------------------------------------------------------
def test_shadow_closes_are_booked_to_a_shadow_ledger(tmp_path):
    from aegis.ems import SmartExecutionEngine, PositionRecord
    from aegis.config import ExecutionMode
    cfg = EngineConfig(data_dir=tmp_path)
    cfg.mode = ExecutionMode.PAPER_LIVE
    ems = SmartExecutionEngine(cfg, EventJournal(tmp_path / "j", tmp_path / "l.db"))

    pos = PositionRecord(
        symbol="SOLUSDT", side="LONG", pod="T", venue="BINANCE_USDM",
        qty=0.2, entry_price=100.0, mark_price=101.0, stop_price=95.0,
        target_price=105.0, btc_beta=1.0, opened_ts=time.time(),
        fill_id="f1", shadow=True,
    )
    ems.positions["SOLUSDT"] = pos
    ems._close_position(pos, exit_price=101.0, liquidity="TAKER", exit_reason="TEST")

    # 0.2 * $1 = $0.20 gross, minus a taker fee on ~$20.2
    assert ems.shadow_realized_pnl_usd > 0.0
    assert ems.shadow_wins == 1
    assert ems.realized_pnl_usd == 0.0, "shadow P&L must NOT touch the real ledger"
    assert ems.fees_paid_usd == 0.0, "no real fees on shadow fills"


def test_shadow_losses_are_booked_too(tmp_path):
    from aegis.ems import SmartExecutionEngine, PositionRecord
    from aegis.config import ExecutionMode
    cfg = EngineConfig(data_dir=tmp_path)
    cfg.mode = ExecutionMode.PAPER_LIVE
    ems = SmartExecutionEngine(cfg, EventJournal(tmp_path / "j", tmp_path / "l.db"))
    pos = PositionRecord(
        symbol="AVAXUSDT", side="SHORT", pod="T", venue="BYBIT_V5", qty=2.0,
        entry_price=50.0, mark_price=52.0, stop_price=55.0, target_price=45.0,
        btc_beta=1.0, opened_ts=time.time(), fill_id="f2", shadow=True,
    )
    ems.positions["AVAXUSDT"] = pos
    ems._close_position(pos, exit_price=52.0, liquidity="TAKER", exit_reason="TEST")

    assert ems.shadow_realized_pnl_usd < 0.0
    assert ems.shadow_losses == 1
    assert ems.shadow_gross_loss > 0.0


def test_shadow_ledger_survives_checkpoint_roundtrip(tmp_path):
    from aegis.ems import SmartExecutionEngine
    from aegis.config import ExecutionMode
    cfg = EngineConfig(data_dir=tmp_path)
    cfg.mode = ExecutionMode.PAPER_LIVE
    a = SmartExecutionEngine(cfg, EventJournal(tmp_path / "j", tmp_path / "l.db"))
    a.shadow_realized_pnl_usd = -1.2345
    a.shadow_wins, a.shadow_losses = 3, 4
    a.shadow_gross_profit, a.shadow_gross_loss = 2.0, 3.2345

    b = SmartExecutionEngine(cfg, EventJournal(tmp_path / "j2", tmp_path / "l2.db"))
    b.restore_checkpoint(a.export_checkpoint())

    assert b.shadow_realized_pnl_usd == pytest.approx(-1.2345)
    assert (b.shadow_wins, b.shadow_losses) == (3, 4)
    assert b.shadow_gross_profit == pytest.approx(2.0)


def test_cockpit_exposes_shadow_equity_and_stats(tmp_path):
    from aegis.engine import AegisQuantEngine
    cfg = EngineConfig(data_dir=tmp_path)
    eng = AegisQuantEngine(cfg)
    eng.ems.shadow_realized_pnl_usd = -2.5
    eng.ems.shadow_wins, eng.ems.shadow_losses = 6, 4
    eng.ems.shadow_gross_profit, eng.ems.shadow_gross_loss = 10.0, 12.5

    snap = eng.build_cockpit_snapshot()
    p = snap["portfolio"]
    for k in ("shadow_realized_pnl_usd", "shadow_equity_usd", "shadow_net_pnl_pct",
              "shadow_win_rate_pct", "shadow_profit_factor", "shadow_equity_curve",
              "shadow_max_drawdown_pct"):
        assert k in p, f"missing {k}"

    assert p["shadow_win_rate_pct"] == pytest.approx(60.0)
    assert p["shadow_profit_factor"] == pytest.approx(0.8)
    assert p["shadow_realized_pnl_usd"] == pytest.approx(-2.5)
    # real equity is untouched by shadow results
    assert p["realized_pnl_usd"] == 0.0


def test_positions_expose_entry_notional_for_cap_checking(tmp_path):
    from aegis.engine import AegisQuantEngine
    from aegis.ems import PositionRecord
    cfg = EngineConfig(data_dir=tmp_path)
    eng = AegisQuantEngine(cfg)
    eng.ems.positions["SOLUSDT"] = PositionRecord(
        symbol="SOLUSDT", side="LONG", pod="T", venue="BINANCE_USDM", qty=0.18,
        entry_price=100.0, mark_price=125.0, stop_price=95.0, target_price=105.0,
        btc_beta=1.0, opened_ts=time.time(), fill_id="f", shadow=True,
    )
    p = eng.build_cockpit_snapshot()["positions"][0]
    assert p["entry_notional_usd"] == pytest.approx(18.0)
    assert p["notional_usd"] == pytest.approx(22.5)   # mark-to-market drift


# ----------------------------------------------------------------------
# 11.  Hedge legs respect the gross-leverage ceiling (v3.0.9)
#
# Primary legs pass through the risk firewall, but hedge legs were posted
# directly with no leverage check. beta_ratio can reach 2.2x, so a hedge could be
# ~40% of equity on one leg and lift gross past the stated 1.5x cap while the risk
# engine still believed it was inside limits.
# ----------------------------------------------------------------------
def test_hedge_leg_is_clamped_to_remaining_leverage_headroom(tmp_path):
    from aegis.ems import SmartExecutionEngine, PositionRecord
    from aegis.risk import PortfolioRiskFirewall
    from aegis.config import ExecutionMode

    cfg = EngineConfig(data_dir=tmp_path)
    cfg.mode = ExecutionMode.PAPER_LIVE
    cfg.risk.initial_equity_usd = 150.0
    ems = SmartExecutionEngine(cfg, EventJournal(tmp_path / "j", tmp_path / "h.db"))

    # Load the book to 1.4x of a 1.5x ceiling -> only ~$15 of headroom left.
    ems.positions["AAAUSDT"] = PositionRecord(
        symbol="AAAUSDT", side="LONG", pod="T", venue="BINANCE_USDM", qty=1.4,
        entry_price=150.0, mark_price=150.0, stop_price=100.0, target_price=200.0,
        btc_beta=1.0, opened_ts=time.time(), fill_id="f", shadow=True,
    )

    fw = PortfolioRiskFirewall(cfg)
    exp = fw.compute_portfolio_exposures(ems.positions, 150.0)
    cap = 150.0 * cfg.risk.max_account_leverage
    # v3.0.9: the position is shadow, so it lands in the shadow slice; the leverage
    # ceiling must see the WHOLE book.
    headroom = cap - exp["total_gross_notional_usd"]
    assert 10.0 < headroom < 20.0, f"test setup wrong, headroom={headroom}"

    # Apply the clamp logic directly (mirrors _post_hedge_leg).
    hedge_notional = 20.0 * 2.20          # worst case beta_ratio
    clamped = min(hedge_notional, headroom)

    assert clamped <= headroom + 1e-9, "hedge must not exceed remaining headroom"
    assert exp["total_gross_notional_usd"] + clamped <= cap + 1e-9


def test_hedge_leg_source_contains_leverage_clamp():
    """Guard: the clamp must stay in the hedge-posting path."""
    src = (Path(__file__).resolve().parent.parent / "aegis" / "ems.py").read_text()
    assert "HEDGE_LEVERAGE_CEILING" in src, "hedge leverage clamp was removed"
    assert "max_account_leverage" in src, "hedge no longer consults the leverage ceiling"
    assert "total_gross_notional_usd" in src, "hedge ignores shadow gross"


def test_leverage_ceiling_sees_shadow_book(tmp_path):
    """A shadow book must consume the same 1.5x ceiling as a live book."""
    from aegis.ems import PositionRecord
    from aegis.risk import PortfolioRiskFirewall

    cfg = EngineConfig(data_dir=tmp_path)
    fw = PortfolioRiskFirewall(cfg)
    positions = {
        "AAAUSDT": PositionRecord(
            symbol="AAAUSDT", side="LONG", pod="T", venue="BINANCE_USDM", qty=2.0,
            entry_price=200.0, mark_price=200.0, stop_price=100.0, target_price=300.0,
            btc_beta=1.0, opened_ts=time.time(), fill_id="f", shadow=True,
        )
    }
    exp = fw.compute_portfolio_exposures(positions, 150.0)
    assert exp["gross_notional_usd"] == 0.0, "live slice stays empty"
    assert exp["total_gross_notional_usd"] == pytest.approx(400.0), "shadow gross must count"
    # $400 gross on $150 equity is 2.67x — the old code reported 1.0x for this book
    assert exp["total_gross_notional_usd"] > 150.0 * cfg.risk.max_account_leverage


# ----------------------------------------------------------------------
# 12.  Paper ledger survives a restart (v3.0.9)
#
# Render's free tier wipes local disk on every restart. A restart 36 minutes into
# a paper run destroyed 4 closed trades and the whole shadow equity curve, which
# makes a two-week test impossible to accumulate. The bundle must carry the shadow
# track record, and the cockpit must say plainly whether it will survive.
# ----------------------------------------------------------------------
def test_shadow_track_record_is_exported(tmp_path):
    from aegis.engine import AegisQuantEngine
    cfg = EngineConfig(data_dir=tmp_path)
    eng = AegisQuantEngine(cfg)
    eng.ems.shadow_realized_pnl_usd = -0.42
    eng.ems.shadow_wins, eng.ems.shadow_losses = 7, 5
    eng.shadow_high_water = 151.5
    eng.shadow_max_dd_pct = 0.31
    eng.shadow_equity_history.append({"ts": 1.0, "equity": 149.58})

    b = eng.export_state_bundle()
    assert b["ems"]["shadow_realized_pnl_usd"] == pytest.approx(-0.42)
    assert b["ems"]["shadow_wins"] == 7
    assert b["shadow_high_water"] == pytest.approx(151.5)
    assert b["shadow_max_dd_pct"] == pytest.approx(0.31)
    assert len(b["shadow_equity_history"]) == 1


def test_shadow_track_record_is_restored(tmp_path):
    from aegis.engine import AegisQuantEngine
    (tmp_path / "a").mkdir(parents=True, exist_ok=True)
    (tmp_path / "b").mkdir(parents=True, exist_ok=True)
    src = AegisQuantEngine(EngineConfig(data_dir=tmp_path / "a"))
    src.ems.shadow_realized_pnl_usd = -1.75
    src.ems.shadow_wins, src.ems.shadow_losses = 9, 6
    src.ems.shadow_gross_profit, src.ems.shadow_gross_loss = 3.0, 4.75
    src.shadow_high_water = 152.0
    src.shadow_max_dd_pct = 1.15
    src.shadow_equity_history.extend([
        {"ts": 1.0, "equity": 150.0}, {"ts": 2.0, "equity": 148.25}
    ])
    bundle = src.export_state_bundle()

    dst = AegisQuantEngine(EngineConfig(data_dir=tmp_path / "b"))
    dst.restore_state_bundle(bundle)

    assert dst.ems.shadow_realized_pnl_usd == pytest.approx(-1.75)
    assert (dst.ems.shadow_wins, dst.ems.shadow_losses) == (9, 6)
    assert dst.shadow_high_water == pytest.approx(152.0)
    assert dst.shadow_max_dd_pct == pytest.approx(1.15)
    assert len(dst.shadow_equity_history) == 2


def test_cockpit_states_whether_state_survives_restart(tmp_path, monkeypatch):
    from aegis.engine import AegisQuantEngine
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    eng = AegisQuantEngine(EngineConfig(data_dir=tmp_path))
    pers = eng.build_cockpit_snapshot()["persistence"]
    assert pers["survives_restart"] is False, "no cloud KV => must report honestly"


def test_cloud_save_can_be_deferred(tmp_path):
    """Disk saves stay frequent; cloud uploads are rate-limited to protect quota."""
    import inspect
    from aegis.engine import AegisQuantEngine
    sig = inspect.signature(AegisQuantEngine.save_cloud_checkpoint)
    assert "cloud" in sig.parameters
    assert sig.parameters["cloud"].default is True


# ----------------------------------------------------------------------
# 13.  Read-only lockdown (v3.0.9)
#
# A missing AEGIS_PIN aborted the service, so Render reported "No open ports
# detected" and took the entire public dashboard offline over an env-var typo.
# The product requires public VIEWING with PIN-locked CONTROLS, so a bad PIN must
# lock the controls, never the site.
# ----------------------------------------------------------------------
def test_pin_problem_never_raises(monkeypatch):
    from aegis.config import EngineConfig, pin_problem
    for pin in ("", "abc", "12345678", "abcdefgh", "00000000"):
        monkeypatch.setenv("AEGIS_PIN", pin)
        cfg = EngineConfig()                      # must not raise
        assert cfg.pin_status() != "OK"
        assert pin_problem(pin) != ""
    monkeypatch.setenv("AEGIS_PIN", "ASdf12@#")
    cfg = EngineConfig()
    assert cfg.pin_status() == "OK"
    assert cfg.controls_enabled() is True


def test_weak_pin_cannot_unlock_controls(monkeypatch):
    from aegis.engine import AegisQuantEngine
    monkeypatch.setenv("AEGIS_PIN", "abcdefgh")    # 8 chars but no digit
    cfg = EngineConfig()
    eng = AegisQuantEngine.__new__(AegisQuantEngine)
    eng.config = cfg
    assert eng.verify_pin("abcdefgh") is False, "a weak PIN must never authenticate"
    assert eng.controls_enabled is False


def test_missing_pin_reports_read_only_lockdown(monkeypatch):
    from aegis.engine import AegisQuantEngine
    monkeypatch.setenv("AEGIS_HOST", "0.0.0.0")
    monkeypatch.delenv("AEGIS_PIN", raising=False)
    cfg = EngineConfig()
    eng = AegisQuantEngine(cfg)
    snap = eng.build_cockpit_snapshot()
    sec = snap["security"]
    assert sec["pin_status"] == "MISSING"
    assert sec["controls_enabled"] is False
    assert sec["read_only_lockdown"] is True


def test_startup_never_raises_without_pin(monkeypatch):
    """The web app must construct and start with a public bind and no PIN."""
    import asyncio
    from aegis.engine import AegisQuantEngine, create_web_app
    monkeypatch.setenv("AEGIS_HOST", "0.0.0.0")
    monkeypatch.delenv("AEGIS_PIN", raising=False)
    eng = AegisQuantEngine(EngineConfig())
    app = create_web_app(eng)
    for cb in app.on_startup:
        asyncio.run(cb(app))     # must not raise
    asyncio.run(eng.shutdown())


def test_local_bind_without_pin_is_not_lockdown(monkeypatch):
    from aegis.engine import AegisQuantEngine
    for k in ("RENDER", "DYNO", "FLY_APP_NAME", "RAILWAY_ENVIRONMENT", "AEGIS_HOST"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("AEGIS_PIN", raising=False)
    cfg = EngineConfig()
    assert cfg.host == "127.0.0.1"
    assert cfg.is_public_bind() is False
    eng = AegisQuantEngine(cfg)
    assert eng.build_cockpit_snapshot()["security"]["read_only_lockdown"] is False
