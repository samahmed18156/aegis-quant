from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from aegis.brain import AlphaSignal
from aegis.config import EngineConfig
from aegis.journal import MarketStateSlot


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
        return {
            "gross_notional_usd": round(gross_usd, 2),
            "gross_leverage": round(gross_usd / eq, 4),
            "net_exposure_usd": round(net_usd, 2),
            "net_btc_beta_usd": round(net_btc_beta_usd, 2),
            "net_btc_beta_pct": round(net_btc_beta_usd / eq, 4),
            "unrealized_pnl_usd": round(unrealized_usd, 2),
        }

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

        # 4. Expected Edge >= 2.5x Round-Trip Friction Gate
        sign = 1.0 if sig.side == "BUY" else -1.0
        # 1 hour holding fraction of 8h funding rate headwind (only if paying funding)
        funding_cost_bps = max(0.0, sign * slot.funding_rate_8h * 10_000.0 * 0.25)
        est_friction_bps = (
            2.0 * self.config.ems.maker_fee_bps
            + 0.35 * slot.spread_bps
            + funding_cost_bps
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

        # 5. Calibrated ONNX Meta-Labeler Probability Threshold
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

        if pod_is_shadow:
            self.total_shadow_routed += 1
            return RiskVerdict(
                True,
                True,
                round(max(target_notional, 100.0), 2),
                "SHADOW_QUARANTINE_VIRTUAL",
                round(est_friction_bps, 2),
                0.0,
                round(dd_mult, 3),
            )

        # 7. Gross Account Leverage & Net BTC Beta Correlation Firewall
        min_notional_floor = 11.0 if eq < 400.0 else 50.0
        exp = self.compute_portfolio_exposures(positions, eq)
        avail_notional = max(0.0, eq * inv.max_account_leverage - exp["gross_notional_usd"] - resting_notional_usd)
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

        # Atomic auto-hedged pairs self-neutralize beta upon fill; unhedged legs carry full directional beta!
        effective_beta = (0.05 * slot.btc_beta) if sig.pair_hedge_symbol else slot.btc_beta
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

        self.total_approved += 1
        return RiskVerdict(
            True,
            False,
            round(target_notional, 2),
            "APPROVED",
            round(est_friction_bps, 2),
            round(proj_beta_usd / eq, 4),
            round(dd_mult, 3),
        )
