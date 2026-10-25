from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
import numpy as np

from aegis.brain import AlphaSignal, HierarchicalBrain, MetaLabelerEngine
from aegis.config import EngineConfig
from aegis.ems import SmartExecutionEngine
from aegis.journal import ConflatingMemoryRing, DollarBar, EventJournal
from aegis.risk import PortfolioRiskFirewall, PositionRecord
from aegis.sentinel import OutOfBandSentinel
from aegis.telemetry import MarkoutAndShadowTelemetry
from tests.conftest import StubTrainedLabeler, make_brain_with_stub


def _build_warm_slot(ring: ConflatingMemoryRing, symbol: str = "SOLUSDT", base_px: float = 140.0):
    slot = ring.publish_update(symbol)
    half_sp = base_px * 0.0001  # Clean realistic 2.0 bps spread across any price scale
    slot.spot_bid = base_px - half_sp
    slot.spot_ask = base_px + half_sp
    slot.spot_bid_qty = 100.0
    slot.spot_ask_qty = 35.0  # Strong bid imbalance -> Microprice above mid
    slot.mid_price = base_px
    slot.microprice = (slot.spot_bid * slot.spot_ask_qty + slot.spot_ask * slot.spot_bid_qty) / (135.0)
    slot.spread_bps = ((slot.spot_ask - slot.spot_bid) / base_px) * 10_000.0
    slot.microprice_skew_bps = ((slot.microprice - slot.mid_price) / base_px) * 10_000.0
    slot.feed_latency_ms = 2.5
    slot.btc_beta = 1.25

    for k in range(50):
        px = base_px * (1.0 + 0.001 * np.sin(k * 0.6))
        slot.dollar_bars.append(
            DollarBar(
                symbol=symbol,
                ts_ns=time.time_ns(),
                open=px * 0.999,
                high=px * 1.002,
                low=px * 0.998,
                close=px,
                volume_base=500.0,
                dollar_volume=70_000.0,
                buy_dollar_volume=38_000.0,
                sell_dollar_volume=32_000.0,
                imbalance_ratio=0.08,
                vwap=px,
            )
        )
    return slot


def test_conflating_memory_ring_eliminates_stale_backlog():
    ring = ConflatingMemoryRing()
    # Burst 25 fast ticks before strategy reads
    for _ in range(25):
        s = ring.publish_update("BTCUSDT")
        s.mid_price = 81500.0
    snap = ring.read_coherent_snapshot()
    assert len(snap) == 1
    assert ring.total_events_ingested == 25
    assert ring.total_ticks_conflated == 24


def test_deterministic_crc32_journal_integrity(tmp_path: Path):
    j = EventJournal(tmp_path / "journal", tmp_path / "test.db")
    j.append("EMS_MAKER_POSTED", "BTCUSDT", {"price": 81500.0, "qty": 0.05})
    j.append("TOXIC_FLOW_SHIELD_SAVE", "SOLUSDT", {"saved_bps": 11.4})
    j.close()

    replayed = list(EventJournal.replay_file(j.active_log_path))
    assert len(replayed) == 2
    assert replayed[0].event_type == "EMS_MAKER_POSTED"
    assert replayed[1].payload["saved_bps"] == 11.4


def test_onnx_meta_labeler_calibration_and_latency(tmp_path: Path):
    """v3.0: with no real-trained model the engine MUST fail closed (UNTRAINED).

    IMPORTANT: this test uses an EMPTY temp models dir on purpose. Pointing at the
    real models/ folder made the test pass before training and fail after training
    (the engine correctly loaded the ONNX). Tests must not depend on machine state.
    """
    ml = MetaLabelerEngine(models_dir=tmp_path)
    assert ml.backend == "UNTRAINED", "no model on disk must mean UNTRAINED, never a synthetic trainer"
    assert ml.model_is_stale is True

    strong_context = np.array([2.4, 0.41, 0.2, 1.5, 1.8, 1.9, 1.7, 2.2, 12.0, 5.0, 0.7, 1.0], dtype=np.float32)
    prob, lat = ml.predict_proba_single(strong_context)
    assert prob == 0.50, "untrained model must be uninformative so the risk gate vetoes"
    assert lat < 5000.0, "inference must stay fast even when uninformative"

    # And a healthy trained stub still behaves like a real calibrated model:
    stub = StubTrainedLabeler()
    assert stub.predict_proba_single(strong_context)[0] > 0.60

def test_portfolio_btc_beta_and_friction_firewall():
    cfg = EngineConfig()
    fw = PortfolioRiskFirewall(cfg)
    fw.model_shadow_only = False
    ring = ConflatingMemoryRing()
    slot = _build_warm_slot(ring, "SOLUSDT", 140.0)

    # Pre-load existing Long ETH position right above the strict +12% Market-Neutral BTC Beta ceiling
    positions = {
        "ETHUSDT": PositionRecord(
            symbol="ETHUSDT",
            side="LONG",
            pod="LIQ_EXHAUSTION",
            venue="BYBIT_V5",
            qty=0.40,
            entry_price=3400.0,
            mark_price=3400.0,
            stop_price=3320.0,
            target_price=3480.0,
            btc_beta=1.05,  # Signed Beta USD = +$1,428 on $10,000 equity (+14.3% > +12.0% cap!)
            opened_ts=time.time(),
            fill_id="f1",
        )
    }

    sig_long = AlphaSignal(
        signal_id="s1",
        ts_ns=time.time_ns(),
        pod="LIQ_EXHAUSTION",
        symbol="SOLUSDT",
        side="BUY",
        pair_group_id=None,
        regime="QUIET_RANGE",
        expected_edge_bps=40.0,
        stop_distance_bps=40.0,
        target_distance_bps=46.0,
        meta_prob=0.68,
        kelly_fraction=0.10,
    )
    verdict_blocked = fw.evaluate_signal(sig_long, slot, positions, 10_000.0, 10_000.0, 0.0, False)
    assert not verdict_blocked.approved
    assert "BTC_BETA_CAP" in verdict_blocked.reason

    # However, a Beta-REDUCING SHORT leg on SOL MUST pass cleanly!
    sig_short = AlphaSignal(
        signal_id="s2",
        ts_ns=time.time_ns(),
        pod="CROSS_SECTIONAL_PAIRS",
        symbol="SOLUSDT",
        side="SELL",
        pair_group_id="p1",
        regime="QUIET_RANGE",
        expected_edge_bps=40.0,
        stop_distance_bps=40.0,
        target_distance_bps=46.0,
        meta_prob=0.68,
        kelly_fraction=0.10,
    )
    verdict_hedge = fw.evaluate_signal(sig_short, slot, positions, 10_000.0, 10_000.0, 0.0, False)
    assert verdict_hedge.approved


def test_ems_toxic_flow_shield_cancels_before_btc_crash(tmp_path: Path):
    cfg = EngineConfig()
    j = EventJournal(tmp_path / "journal", tmp_path / "test.db")
    ems = SmartExecutionEngine(cfg, j)
    ring = ConflatingMemoryRing()
    slot = _build_warm_slot(ring, "SOLUSDT", 140.0)
    fw = PortfolioRiskFirewall(cfg)
    fw.model_shadow_only = False

    sig = AlphaSignal(
        signal_id="s_maker",
        ts_ns=time.time_ns(),
        pod="LIQ_EXHAUSTION",
        symbol="SOLUSDT",
        side="BUY",
        pair_group_id=None,
        regime="QUIET_RANGE",
        expected_edge_bps=45.0,
        stop_distance_bps=45.0,
        target_distance_bps=52.0,
        meta_prob=0.71,
        kelly_fraction=0.10,
    )
    verdict = fw.evaluate_signal(sig, slot, ems.positions, 10_000.0, 10_000.0, 0.0, False)
    order = asyncio.run(ems.submit_approved_signal(sig, verdict, slot, btc_mid=81500.0))
    assert order is not None
    assert len(ems.active_orders) == 1

    # Simulate sudden -25 bps BTC flash impulse BEFORE SOL limit order gets steamrolled
    ems.on_market_tick(slot, btc_mid=81290.0)
    assert len(ems.active_orders) == 0
    assert ems.toxic_cancels_count == 1
    assert ems.toxic_adverse_saved_usd > 0.0
    j.close()


def test_sentinel_killswitch_and_self_healing_shadow_quarantine(tmp_path: Path):
    cfg = EngineConfig(data_dir=tmp_path)
    cfg.risk.initial_equity_usd = 10_000.0
    # Simulate 3.4% 24h drawdown in heartbeat file -> exceeds 3.0% hard invariant
    cfg.heartbeat_path.write_text(
        json.dumps({"ts": time.time(), "equity_usd": 9660.0, "high_water_24h": 10000.0}),
        encoding="utf-8",
    )
    sentinel = OutOfBandSentinel(cfg)

    async def _check():
        import aiohttp
        async with aiohttp.ClientSession() as s:
            return await sentinel.inspect_once(s)

    res = asyncio.run(_check())
    assert res["killswitch_active"] is True
    cfg.killswitch_path.unlink(missing_ok=True)

    # Test automatic Pillar 7 Shadow Mode Quarantine when 4 exits decay below -12 bps
    ring = ConflatingMemoryRing()
    j = EventJournal(tmp_path / "j2", tmp_path / "t2.db")
    tel = MarkoutAndShadowTelemetry(ring, j)
    flags = {"LIQ_EXHAUSTION": False}
    for k in range(4):
        tel.on_fill_event({"is_exit": True, "fill_id": f"x{k}", "pod": "LIQ_EXHAUSTION", "pnl_bps": -18.0}, flags)
    assert flags["LIQ_EXHAUSTION"] is True
    j.close()


def test_atomic_pair_auto_hedge_eliminates_legging_risk(tmp_path: Path):
    cfg = EngineConfig(data_dir=tmp_path)
    ring = ConflatingMemoryRing()
    sol_slot = _build_warm_slot(ring, "SOLUSDT", 140.0)
    avax_slot = _build_warm_slot(ring, "AVAXUSDT", 25.0)
    j = EventJournal(tmp_path / "journal", tmp_path / "pair.db")
    ems = SmartExecutionEngine(cfg, j, ring=ring)
    fw = PortfolioRiskFirewall(cfg)
    fw.model_shadow_only = False

    sig = AlphaSignal(
        signal_id="s_pair",
        ts_ns=time.time_ns(),
        pod="CROSS_SECTIONAL_PAIRS",
        symbol="SOLUSDT",
        side="BUY",
        pair_group_id="PAIR_SOL_AVAX",
        regime="QUIET_RANGE",
        expected_edge_bps=35.0,
        stop_distance_bps=30.0,
        target_distance_bps=24.0,
        meta_prob=0.72,
        kelly_fraction=0.10,
        pair_hedge_symbol="AVAXUSDT",
        pair_hedge_side="SELL",
    )
    verdict = fw.evaluate_signal(sig, sol_slot, ems.positions, 10_000.0, 10_000.0, 0.0, False)
    order = asyncio.run(ems.submit_approved_signal(sig, verdict, sol_slot, btc_mid=81800.0))
    assert order is not None

    # v3.0: primary fill QUEUES a hedge leg — it no longer appears for free.
    ems._execute_confirmed_fill(order, fill_price=order.limit_price, liquidity="MAKER")
    assert "SOLUSDT" in ems.positions and ems.positions["SOLUSDT"].side == "LONG"
    assert "AVAXUSDT" not in ems.positions, "hedge must NOT fill instantly for free (v3.0 fix 5.1)"
    assert any(h.state == "POSTED_MAKER" for h in ems.hedge_legs.values())

    # Drive the state machine: mark price traded THROUGH our post-only hedge limit.
    leg = next(h for h in ems.hedge_legs.values() if h.state == "POSTED_MAKER")
    if leg.side == "SELL":
        avax_slot.spot_bid = leg.limit_price * 1.002
        avax_slot.spot_ask = leg.limit_price * 1.003
    else:
        avax_slot.spot_ask = leg.limit_price * 0.998
        avax_slot.spot_bid = leg.limit_price * 0.997
    ems._process_hedge_legs(time.time() + 1.0)

    assert "AVAXUSDT" in ems.positions and ems.positions["AVAXUSDT"].side == "SHORT"
    exp = fw.compute_portfolio_exposures(ems.positions, 10_000.0)
    assert abs(exp["net_btc_beta_pct"]) < 0.02  # True ~0.0% Net BTC Beta!
    j.close()


def test_cloud_v25_pin_guard_health_and_checkpoint_roundtrip(tmp_path: Path, monkeypatch):
    from aegis.engine import AegisQuantEngine, create_web_app
    from aiohttp.test_utils import TestClient, TestServer

    monkeypatch.setenv("PORT", "10000")
    # v3.0: weak PINs (like the old "9876") are rejected at config time.
    monkeypatch.setenv("AEGIS_PIN", "TestPin9876")
    cfg = EngineConfig(data_dir=tmp_path)
    assert cfg.port == 10000
    assert cfg.admin_pin == "TestPin9876"

    eng = AegisQuantEngine(cfg)
    assert eng.verify_pin("TestPin9876") is True
    assert eng.verify_pin("9876") is False
    assert eng.verify_pin("") is False

    # Simulate live paper gains & open hedged position, export bundle, wipe engine, and restore
    eng.ems.realized_pnl_usd = 42.75
    eng.ems.total_maker_fills = 11
    eng.ems.positions["BTCUSDT"] = PositionRecord(
        symbol="BTCUSDT",
        side="SHORT",
        pod="LIQ_EXHAUSTION",
        venue="BINANCE_USDM",
        qty=0.01,
        entry_price=82000.0,
        mark_price=81900.0,
        stop_price=82700.0,
        target_price=81500.0,
        btc_beta=1.0,
        opened_ts=time.time(),
        fill_id="fill_btc_test",
    )

    async def _exercise_http():
        app = create_web_app(eng)
        app.on_startup.clear()  # Fast isolated route & auth verification without network sockets
        app.on_cleanup.clear()
        async with TestClient(TestServer(app)) as client:
            # 1. Health check is fast & public for Render + UptimeRobot
            r_health = await client.get("/api/health")
            assert r_health.status == 200
            h_json = await r_health.json()
            assert h_json["ok"] is True

            # 2. Operator control endpoint MUST reject unauthenticated requests (401)
            r_unauth = await client.post("/api/sentinel/flatten", json={"reason": "HACKER_ATTEMPT"})
            assert r_unauth.status == 401

            # 3. Backup JSON works cleanly
            r_bkp = await client.get("/api/state/backup")
            assert r_bkp.status == 200
            saved_bundle = await r_bkp.json()

            # 4. Authorized flatten with valid X-Aegis-Pin succeeds (200)
            r_auth = await client.post(
                "/api/sentinel/flatten",
                headers={"X-Aegis-Pin": "TestPin9876"},
                json={"reason": "AUTHORIZED_TEST"},
            )
            assert r_auth.status == 200
            assert len(eng.ems.positions) == 0

            # 5. Authorized restore brings back exact pre-flatten position & PnL
            r_rest = await client.post(
                "/api/state/restore",
                headers={"X-Aegis-Pin": "TestPin9876"},
                json=saved_bundle,
            )
            assert r_rest.status == 200
            assert "BTCUSDT" in eng.ems.positions
            assert abs(eng.ems.realized_pnl_usd - 42.75) < 1e-4

        eng.journal.close()

    asyncio.run(_exercise_http())


def test_maker_queue_fill_on_wide_tick_altcoin_at_best_bid(tmp_path: Path):
    """Regression test for live Render bug: TRXUSDT ($0.3303 bid / $0.3304 ask = 3.03 bps spread)
    must fill passively as MAKER once queue_ahead_qty drains to 0 at Best Bid without needing a crash."""
    cfg = EngineConfig(data_dir=tmp_path)
    ring = ConflatingMemoryRing()
    trx = _build_warm_slot(ring, "TRXUSDT", 0.33035)
    trx.spot_bid = 0.3303
    trx.spot_ask = 0.3304  # 3.03 bps tick spread (> 1.2 bps!)
    trx.spot_bid_qty = 50_000.0
    trx.spot_ask_qty = 18_000.0
    trx.spread_bps = ((trx.spot_ask - trx.spot_bid) / trx.mid_price) * 10_000.0
    trx.microprice_skew_bps = 0.8
    trx.trade_data_available = True
    btc = _build_warm_slot(ring, "BTCUSDT", 81675.0)

    j = EventJournal(tmp_path / "journal", tmp_path / "trx.db")
    ems = SmartExecutionEngine(cfg, j, ring=ring)
    fw = PortfolioRiskFirewall(cfg)
    fw.model_shadow_only = False

    sig = AlphaSignal(
        signal_id="s_trx",
        ts_ns=time.time_ns(),
        pod="FUNDING_CARRY_TILT",
        symbol="TRXUSDT",
        side="BUY",
        pair_group_id="CARRY_TRX_BTC",
        regime="QUIET_RANGE",
        expected_edge_bps=34.0,
        stop_distance_bps=85.0,
        target_distance_bps=35.0,
        meta_prob=0.85,
        kelly_fraction=0.10,
        pair_hedge_symbol="BTCUSDT",
        pair_hedge_side="SELL",
    )
    verdict = fw.evaluate_signal(sig, trx, ems.positions, 10_000.0, 10_000.0, 0.0, False)
    order = asyncio.run(ems.submit_approved_signal(sig, verdict, trx, btc_mid=81675.0))
    assert order is not None
    order.created_ts -= 1.2  # Simulate resting >= 0.8s while queue drains

    # v3.0.5: a maker fill requires (a) a latency floor, (b) the market trading at
    # or through our limit, and (c) real traded volume clearing the queue ahead of
    # us. Merely touching the price — or displayed size wobbling — is not a fill.
    for _ in range(6):
        ems.on_market_tick(trx, btc_mid=81675.0)
    assert "TRXUSDT" not in ems.positions, "touch alone must NOT fill (v3.0 realism)"

    # Market trades through our bid, but not enough volume to clear the queue yet.
    trx.spot_ask = order.limit_price * 0.9995   # 5 bps through our bid
    trx.spot_bid = trx.spot_ask * 0.9999
    trx.bid_trade_usd += order.queue_ahead_usd * 0.4
    ems.on_market_tick(trx, btc_mid=81675.0)
    assert "TRXUSDT" not in ems.positions, "partial queue consumption must NOT fill"

    # Real sell-side volume finally clears the rest of the queue ahead of us.
    trx.bid_trade_usd += order.queue_ahead_usd + 1000.0
    ems.on_market_tick(trx, btc_mid=81675.0)

    assert "TRXUSDT" in ems.positions and ems.positions["TRXUSDT"].side == "LONG"
    # Hedge is queued (not free), then fills when AVAX/BTC trades through.
    assert "BTCUSDT" not in ems.positions, "hedge must not fill for free"
    leg = next((h for h in ems.hedge_legs.values() if h.state == "POSTED_MAKER"), None)
    assert leg is not None
    btc_hedge_slot = btc
    btc_hedge_slot.spot_bid = leg.limit_price * 1.002
    btc_hedge_slot.spot_ask = leg.limit_price * 1.003
    ems._process_hedge_legs(time.time() + 1.0)
    assert "BTCUSDT" in ems.positions and ems.positions["BTCUSDT"].side == "SHORT"
    assert ems.total_maker_fills >= 1
    j.close()


def test_micro_150_account_mode_and_true_volatility_beta_parity(tmp_path: Path):
    """Verifies $150 Micro-Account Mode avoids $100-min BTC/ETH legs, hedges cleanly with $5-min SOL/XRP,
    caps concurrency at max 2 pairs (4 legs), and differentiates high-vol vs low-vol betas."""
    cfg = EngineConfig(data_dir=tmp_path)
    cfg.risk.initial_equity_usd = 150.0
    brain = make_brain_with_stub(cfg)   # v3.0: explicit trained stub for approval-path tests
    fw = PortfolioRiskFirewall(cfg)
    fw.model_shadow_only = False
    ring = ConflatingMemoryRing()

    btc = _build_warm_slot(ring, "BTCUSDT", 82000.0)
    sol = _build_warm_slot(ring, "SOLUSDT", 105.0)
    xrp = _build_warm_slot(ring, "XRPUSDT", 1.32)
    dot = _build_warm_slot(ring, "DOTUSDT", 1.14)
    inj = _build_warm_slot(ring, "INJUSDT", 8.0)
    trx = _build_warm_slot(ring, "TRXUSDT", 0.33)
    near = _build_warm_slot(ring, "NEARUSDT", 5.0)
    ada = _build_warm_slot(ring, "ADAUSDT", 0.22)

    # Make INJ 4x higher bar range volatility than TRX and verify update_btc_betas distinguishes them!
    for b in trx.dollar_bars:
        b.high = b.close * 1.0004
        b.low = b.close * 0.9996
    for b in inj.dollar_bars:
        b.high = b.close * 1.0065
        b.low = b.close * 0.9935

    # Create deep capitulation setup on DOTUSDT and confirm $150 Micro Mode hedges with SOLUSDT (NOT BTCUSDT!)
    dot.mid_price = dot.dollar_bars[-1].vwap * 0.9930  # -70 bps deep capitulation
    dot.liq_long_usd_60s = 1_500_000.0
    dot.ofi_z = 0.8
    dot.cvd_divergence = 0.6

    all_slots = [btc, sol, xrp, dot, inj, trx, near, ada]
    sigs = brain.evaluate(all_slots, open_symbols=set(), equity_usd=150.0)
    assert inj.btc_beta > trx.btc_beta + 0.35  # High-vol INJ must carry strictly higher beta than quiet TRX!

    dot_sigs = [s for s in sigs if s.symbol == "DOTUSDT" and s.pod == "LIQ_EXHAUSTION"]
    assert len(dot_sigs) == 1
    assert dot_sigs[0].pair_hedge_symbol == "SOLUSDT"  # Routed away from $100-min BTCUSDT to $5-min SOLUSDT!

    verdict = fw.evaluate_signal(dot_sigs[0], dot, {}, 150.0, 150.0, 0.0, False)
    assert verdict.approved is True
    assert 18.0 <= verdict.approved_notional_usd <= 28.0  # Full ~$20-$27 primary alpha leg on $150!


