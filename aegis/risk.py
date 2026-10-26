from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from aegis.brain import AlphaSignal
from aegis.config import EngineConfig
from aegis.journal import MarketStateSlot

# v3.0.4: residual beta assumed while a hedge leg is declared but not yet filled.
# Reflects bounded legging risk, not a claim that the pair is already neutral.
PARTIAL_HEDGE_RESIDUAL = 0.35


@dataclass
class PositionRecord:
    symbol: str
    side: str                  # "LONG" or "SHORT"
    pod: str
    venue: str
    qty: float
    entry_price: float
    mark_price: float
    stop_price: float          # Exchange-side catastrophic STOP_MARKET (reduceOnly=True)
    target_price: float
    btc_beta: float
    opened_ts: float
    fill_id: str
    pair_group_id: Optional[str] = None
    shadow: bool = False

    @property
    def notional_usd(self) -> float:
        return abs(self.qty * self.mark_price)

    @property
    def signed_notional_usd(self) -> float:
        return self.notional_usd if self.side == "LONG" else -self.notional_usd

    @property
    def unrealized_pnl_usd(self) -> float:
        if self.side == "LONG":
            return (self.mark_price - self.entry_price) * self.qty
        return (self.entry_price - self.mark_price) * self.qty

    @property
    def unrealized_pnl_bps(self) -> float:
        base = max(self.entry_price * self.qty, 1e-9)
        return (self.unrealized_pnl_usd / base) * 10_000.0


@dataclass
class RiskVerdict:
    approved: bool
    shadow_only: bool
    approved_notional_usd: float
    reason: str
    estimated_friction_bps: float
    projected_net_beta_pct: float
    drawdown_throttle_mult: float


class PortfolioRiskFirewall:
    """
    Pillar 4: Hard Independent Risk Firewall between Alpha Brain and Smart EMS.
    Enforces BTC Beta correlation limits, 2.5x Friction Gate, Stale Feed Lock,
    Leverage Caps, and Rolling 24h Drawdown Throttling.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        # v3.0 (2.4): set by the engine. True => all signals are shadow-only (no real orders).
        self.model_shadow_only: bool = True   # fail-closed default
        self.total_approved: int = 0
        self.total_vetoed: int = 0
        self.total_shadow_routed: int = 0
        self.veto_breakdown: Dict[str, int] = {}

    def _bump_veto(self, code: str) -> None:
        self.total_vetoed += 1
        self.veto_breakdown[code] = self.veto_breakdown.get(code, 0) + 1

    def compute_portfolio_exposures(
        self,
        positions: Dict[str, PositionRecord],
        equity_usd: float,
    ) -> Dict[str, float]:
        eq = max(equity_usd, 1.0)
        live_positions = [p for p in positions.values() if not p.shadow]
        gross_usd = sum(p.notional_usd for p in live_positions)
        net_usd = sum(p.signed_notional_usd for p in live_positions)
        net_btc_beta_usd = sum(p.signed_notional_usd * p.btc_beta for p in live_positions)
        unrealized_usd = sum(p.unrealized_pnl_usd for p in live_positions)

        # v3.0: shadow book is measured separately so paper-mode pair neutrality is verifiable.
        shadow_positions = [p for p in positions.values() if p.shadow]
        shadow_beta_usd = sum(p.signed_notional_usd * p.btc_beta for p in shadow_positions)
        shadow_gross = sum(p.notional_usd for p in shadow_positions)
        shadow_upnl = sum(p.unrealized_pnl_usd for p in shadow_positions)
        return {
            "gross_notional_usd": round(gross_usd, 2),
            "gross_leverage": round(gross_usd / eq, 4),
            "net_exposure_usd": round(net_usd, 2),
            "net_btc_beta_usd": round(net_btc_beta_usd, 2),
            "net_btc_beta_pct": round(net_btc_beta_usd / eq, 4),
            "unrealized_pnl_usd": round(unrealized_usd, 2),
            "shadow_positions": len(shadow_positions),
            "shadow_gross_notional_usd": round(shadow_gross, 2),
            "shadow_net_btc_beta_pct": round(shadow_beta_usd / eq, 4),
            "shadow_unrealized_pnl_usd": round(shadow_upnl, 2),
            # v3.0.7: gross across the WHOLE book. On a shadow-only deployment the
            # live slice is empty, so using gross_notional_usd alone made the 1.5x
            # leverage ceiling invisible and the shadow book could grow unbounded.
            "total_gross_notional_usd": round(gross_usd + shadow_gross, 2),
        }

    def _hedge_leg_confirmed(self, positions: Dict[str, PositionRecord], pair_group_id: Optional[str]) -> bool:
        """v3.0: Hedge leg is 'confirmed' only when BOTH legs of the pair have real filled positions."""
        if not pair_group_id:
            return False
        legs = [p for p in positions.values() if p.pair_group_id == pair_group_id and not p.shadow]
        return len(legs) >= 2

    def evaluate_signal(
        self,
        sig: AlphaSignal,
        slot: MarketStateSlot,
        positions: Dict[str, PositionRecord],
        equity_usd: float,
        high_water_24h: float,
        resting_notional_usd: float,
        pod_is_shadow: bool,
    ) -> RiskVerdict:
        inv = self.config.risk
        eq = max(equity_usd, 1.0)

        # 1. Hard Kill-Switch lockfile check
        if self.config.killswitch_path.exists():
            self._bump_veto("KILL_SWITCH_LOCKED")
            return RiskVerdict(False, False, 0.0, "KILL_SWITCH_LOCKED", 0.0, 0.0, 0.0)

        # 1b. Sniper Concurrency Cap: concentrate capital strictly into Top-N highest-conviction pairs!
        max_legs = 4 if eq < 400.0 else (inv.max_open_pairs * 2)
        if len(positions) >= max_legs:
            self._bump_veto("MAX_CONCURRENT_PAIRS_ACTIVE")
            return RiskVerdict(False, False, 0.0, f"MAX_PAIRS_ACTIVE ({len(positions)//2}/{max_legs//2})", 0.0, 0.0, 1.0)
        dd_pct = max(0.0, (high_water_24h - eq) / max(high_water_24h, 1.0))
        if dd_pct >= inv.max_daily_drawdown_pct:
            self._bump_veto("MAX_DAILY_DRAWDOWN")
            return RiskVerdict(False, False, 0.0, f"MAX_DAILY_DRAWDOWN ({dd_pct*100:.2f}%)", 0.0, 0.0, 0.0)

        if dd_pct <= inv.drawdown_throttle_start_pct:
            dd_mult = 1.0
        else:
            span = max(inv.max_daily_drawdown_pct - inv.drawdown_throttle_start_pct, 1e-6)
            dd_mult = max(0.15, 1.0 - (dd_pct - inv.drawdown_throttle_start_pct) / span)

        # 3. Data Freshness & Spread Toxicity Lock
        if slot.feed_latency_ms > inv.max_feed_staleness_ms:
            self._bump_veto("STALE_MARKET_FEED")
            return RiskVerdict(False, False, 0.0, f"STALE_MARKET_FEED ({slot.feed_latency_ms:.0f}ms)", 0.0, 0.0, dd_mult)

        if slot.spread_bps > inv.max_spread_bps:
            self._bump_veto("SPREAD_TOXIC")
            return RiskVerdict(False, False, 0.0, f"SPREAD_TOXIC ({slot.spread_bps:.2f}bps)", 0.0, 0.0, dd_mult)

        # 4. Expected Edge >= 2.5x Round-Trip Friction Gate (v3.0: includes taker stop-exit, slippage, funding)
        sign = 1.0 if sig.side == "BUY" else -1.0
        # 1 hour holding fraction of 8h funding rate headwind (only if paying funding)
        funding_cost_bps = max(0.0, sign * slot.funding_rate_8h * 10_000.0 * 0.25)
        # v3.0: add taker stop-exit cost + realistic slippage haircut
        taker_stop_cost_bps = inv.catastrophic_stop_pct * 100.0 * 0.5  # expected half of stop width in bps
        slippage_haircut_bps = max(1.0, 0.5 * slot.spread_bps)  # conservative adverse-selection haircut
        est_friction_bps = (
            2.0 * self.config.ems.maker_fee_bps        # round-trip maker fees
            + self.config.ems.taker_fee_bps * 0.3       # partial taker fallback on hedge leg
            + 0.35 * slot.spread_bps                    # spread crossing
            + slippage_haircut_bps                      # adverse selection
            + funding_cost_bps                          # funding headwind
            + taker_stop_cost_bps                       # expected stop-exit cost
        )
        min_required_edge = inv.min_edge_to_friction_ratio * est_friction_bps
        if sig.expected_edge_bps < min_required_edge:
            self._bump_veto("INSUFFICIENT_EDGE_VS_FRICTION")
            return RiskVerdict(
                False,
                False,
                0.0,
                f"EDGE_BELOW_2.5X_COST ({sig.expected_edge_bps:.1f} < {min_required_edge:.1f}bps)",
                round(est_friction_bps, 2),
                0.0,
                dd_mult,
            )

        # 5b. v3.0 (2.4) FAIL-CLOSED: an untrained or stale model may NEVER place real orders.
        # Shadow trading STILL proceeds — that is how you gather the evidence you need.
        # We deliberately bypass the meta-probability gate here because an UNTRAINED model
        # returns an uninformative 0.50 and would otherwise veto everything, leaving you
        # with zero paper data. Shadow orders cost nothing, so allowing them is safe.
        forced_shadow = self.model_shadow_only and not pod_is_shadow
        if self.model_shadow_only:
            pod_is_shadow = True

        # 5. Calibrated ONNX Meta-Labeler Probability Threshold (real orders only)
        if not self.model_shadow_only:
            if sig.meta_prob < self.config.meta_prob_threshold or sig.kelly_fraction <= 0.004:
                self._bump_veto("META_LABELER_LOW_CONFIDENCE")
                return RiskVerdict(
                    False,
                    False,
                    0.0,
                    f"ONNX_META_FILTER (p={sig.meta_prob:.2f} < {self.config.meta_prob_threshold:.2f})",
                    round(est_friction_bps, 2),
                    0.0,
                    dd_mult,
                )

        # 6. Shadow Quarantine routing (Zero real capital exposed, full live book virtual tracking)
        min_exchange_floor = 20.0 if eq < 400.0 else 120.0
        target_notional = max(eq * sig.kelly_fraction * dd_mult, min_exchange_floor)
        target_notional = min(target_notional, eq * inv.max_single_position_pct)

        # 7. Gross Account Leverage & Net BTC Beta Correlation Firewall
        min_notional_floor = 11.0 if eq < 400.0 else 50.0
        exp = self.compute_portfolio_exposures(positions, eq)
        # v3.0.7: judge available leverage against the book this order will join.
        # A shadow order adds gross to the shadow book, which the live-only
        # gross_notional_usd figure ignored entirely.
        book_gross = exp["total_gross_notional_usd"] if pod_is_shadow else exp["gross_notional_usd"]
        avail_notional = max(0.0, eq * inv.max_account_leverage - book_gross - resting_notional_usd)
        target_notional = min(target_notional, avail_notional)
        if target_notional < min_notional_floor:
            self._bump_veto("MAX_LEVERAGE_CEILING")
            return RiskVerdict(
                False,
                False,
                0.0,
                "MAX_LEVERAGE_CEILING",
                round(est_friction_bps, 2),
                exp["net_btc_beta_pct"],
                round(dd_mult, 3),
            )

        # v3.0.4: Beta firewall grades exposure by how much of the pair is actually filled.
        #
        #   no hedge declared          -> FULL beta (a naked directional leg)
        #   hedge declared, not filled -> 0.35 x beta (legging risk is real, but bounded:
        #                                 the hedge is submitted the instant the primary
        #                                 fills and the leg-risk machine flattens on failure)
        #   hedge confirmed (both legs)-> 0.05 x beta (genuinely neutral)
        #
        # An earlier version treated an unfilled hedge as full beta, which made it
        # mathematically impossible to open a NEW pair at $400: the first leg always
        # arrives unconfirmed, so every pair was vetoed by its own firewall.
        if not sig.pair_hedge_symbol:
            effective_beta = slot.btc_beta
            hedge_state = "NAKED"
        elif self._hedge_leg_confirmed(positions, sig.pair_group_id):
            effective_beta = 0.05 * slot.btc_beta
            hedge_state = "CONFIRMED"
        else:
            effective_beta = PARTIAL_HEDGE_RESIDUAL * slot.btc_beta
            hedge_state = "PENDING"
        trade_signed_beta_usd = sign * target_notional * effective_beta
        current_beta_usd = exp["net_btc_beta_usd"]
        proj_beta_usd = current_beta_usd + trade_signed_beta_usd
        max_beta_usd = eq * inv.max_net_btc_beta_pct

        # Allow trades that REDUCE portfolio net beta; clamp or veto trades pushing beyond +-12% BTC Beta cap
        if abs(proj_beta_usd) > max_beta_usd and abs(proj_beta_usd) > abs(current_beta_usd):
            headroom_beta_usd = max(0.0, max_beta_usd - abs(current_beta_usd))
            clipped_notional = headroom_beta_usd / max(effective_beta, 0.25)
            if clipped_notional < min_notional_floor:
                self._bump_veto("PORTFOLIO_BTC_BETA_CAP")
                return RiskVerdict(
                    False,
                    False,
                    0.0,
                    f"BTC_BETA_CAP ({proj_beta_usd/eq:+.1%} > ±{inv.max_net_btc_beta_pct:.0%})",
                    round(est_friction_bps, 2),
                    round(proj_beta_usd / eq, 4),
                    round(dd_mult, 3),
                )
            target_notional = clipped_notional
            proj_beta_usd = current_beta_usd + sign * target_notional * effective_beta

        # v3.0.4: shadow orders pass through the SAME leverage and beta firewall as real
        # orders, so paper results describe the account the operator actually intends to
        # trade. Previously shadow returned early with a hardcoded $100 floor and skipped
        # these caps entirely — on $150 that was 67% of equity per leg.
        if pod_is_shadow:
            self.total_shadow_routed += 1
            reason = "SHADOW_UNTRAINED_MODEL" if forced_shadow else "SHADOW_QUARANTINE_VIRTUAL"
            return RiskVerdict(
                True,
                True,
                round(target_notional, 2),
                reason,
                round(est_friction_bps, 2),
                round(proj_beta_usd / eq, 4),
                round(dd_mult, 3),
            )

        self.total_approved += 1
        return RiskVerdict(
            True,
            False,
            round(target_notional, 2),
            f"APPROVED [{hedge_state}]",
            round(est_friction_bps, 2),
            round(proj_beta_usd / eq, 4),
            round(dd_mult, 3),
        )
