from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from aegis.journal import ConflatingMemoryRing, EventJournal


@dataclass
class MarkoutTracker:
    fill_id: str
    symbol: str
    pod: str
    side: str               # "BUY" or "SELL"
    fill_price: float
    ts_fill: float
    shadow: bool = False
    m_1s_bps: Optional[float] = None
    m_5s_bps: Optional[float] = None
    m_15s_bps: Optional[float] = None
    m_60s_bps: Optional[float] = None
    m_300s_bps: Optional[float] = None
    exit_bps: Optional[float] = None


class MarkoutAndShadowTelemetry:
    """
    Pillar 7: Post-Trade Multi-Horizon Markout Engine & Self-Healing Shadow Allocator.
    Diagnoses Execution Adverse Selection (+1s/+5s) vs Strategy Signal Decay (+60s/+300s),
    automatically quarantining decaying Alpha Pods to 0.0x Shadow Mode until edge recovers.
    """

    def __init__(self, ring: ConflatingMemoryRing, journal: EventJournal) -> None:
        self.ring = ring
        self.journal = journal
        self.trackers: Dict[str, MarkoutTracker] = {}
        self.completed: Deque[MarkoutTracker] = deque(maxlen=200)
        self.pod_scores: Dict[str, Deque[float]] = {
            "LIQ_EXHAUSTION": deque(maxlen=12),
            "CROSS_SECTIONAL_PAIRS": deque(maxlen=12),
            "FUNDING_CARRY_TILT": deque(maxlen=12),
        }

    def on_fill_event(self, event: Dict[str, Any], pod_shadow_flags: Dict[str, bool]) -> None:
        if event.get("is_exit"):
            fid = event["fill_id"]
            tr = self.trackers.get(fid)
            pnl_bps = float(event.get("pnl_bps", 0.0))
            pod = event["pod"]
            if tr is not None:
                tr.exit_bps = round(pnl_bps, 2)
                self._persist(tr)
            q = self.pod_scores.setdefault(pod, deque(maxlen=12))
            q.append(pnl_bps)
            self._evaluate_shadow_quarantine(pod, pod_shadow_flags)
            return

        tr = MarkoutTracker(
            fill_id=event["fill_id"],
            symbol=event["symbol"],
            pod=event["pod"],
            side=event["side"],
            fill_price=float(event["price"]),
            ts_fill=time.time(),
            shadow=bool(event.get("shadow", False)),
        )
        self.trackers[tr.fill_id] = tr
        self.completed.appendleft(tr)

    def _evaluate_shadow_quarantine(self, pod: str, pod_shadow_flags: Dict[str, bool]) -> None:
        scores = list(self.pod_scores.get(pod, []))
        if len(scores) < 4:
            return
        avg_bps = sum(scores[-4:]) / 4.0
        currently_shadow = pod_shadow_flags.get(pod, False)
        if not currently_shadow and avg_bps < -12.0:
            pod_shadow_flags[pod] = True
            self.journal.append(
                "AUTO_SHADOW_QUARANTINE_ENGAGED",
                pod,
                {"pod": pod, "rolling_4trade_bps": round(avg_bps, 2), "action": "CAPITAL_SCALED_TO_0X"},
            )
        elif currently_shadow and avg_bps > 2.5:
            pod_shadow_flags[pod] = False
            self.journal.append(
                "AUTO_SHADOW_RECOVERY_PROMOTED",
                pod,
                {"pod": pod, "rolling_4trade_bps": round(avg_bps, 2), "action": "CAPITAL_RESTORED_LIVE"},
            )

    def tick_markouts(self) -> None:
        now = time.time()
        to_remove: List[str] = []
        for fid, tr in self.trackers.items():
            slot = self.ring.slots.get(tr.symbol)
            if slot is None or slot.mid_price <= 0:
                continue
            dt = now - tr.ts_fill
            sign = 1.0 if tr.side == "BUY" else -1.0
            markout_bps = round(sign * ((slot.mid_price - tr.fill_price) / max(tr.fill_price, 1e-9)) * 10_000.0, 2)

            changed = False
            if dt >= 1.0 and tr.m_1s_bps is None:
                tr.m_1s_bps = markout_bps
                changed = True
            if dt >= 5.0 and tr.m_5s_bps is None:
                tr.m_5s_bps = markout_bps
                changed = True
            if dt >= 15.0 and tr.m_15s_bps is None:
                tr.m_15s_bps = markout_bps
                changed = True
            if dt >= 60.0 and tr.m_60s_bps is None:
                tr.m_60s_bps = markout_bps
                changed = True
            if dt >= 300.0 and tr.m_300s_bps is None:
                tr.m_300s_bps = markout_bps
                changed = True
                to_remove.append(fid)

            if changed and not tr.shadow:
                self._persist(tr)

        for fid in to_remove:
            self.trackers.pop(fid, None)

    def _persist(self, tr: MarkoutTracker) -> None:
        self.journal.upsert_markout_sql(
            {
                "fill_id": tr.fill_id,
                "symbol": tr.symbol,
                "pod": tr.pod,
                "side": tr.side,
                "fill_price": tr.fill_price,
                "ts_fill": tr.ts_fill,
                "m_1s_bps": tr.m_1s_bps,
                "m_5s_bps": tr.m_5s_bps,
                "m_15s_bps": tr.m_15s_bps,
                "m_60s_bps": tr.m_60s_bps,
                "m_300s_bps": tr.m_300s_bps,
                "exit_bps": tr.exit_bps,
            }
        )

    def summary_curve(self) -> Dict[str, Any]:
        rows = list(self.completed)

        def _avg(attr: str) -> float:
            vals = [getattr(r, attr) for r in rows if getattr(r, attr) is not None]
            return round(sum(vals) / len(vals), 2) if vals else 0.0

        pod_stats: Dict[str, Dict[str, Any]] = {}
        for pod in ("LIQ_EXHAUSTION", "CROSS_SECTIONAL_PAIRS", "FUNDING_CARRY_TILT"):
            p_rows = [r for r in rows if r.pod == pod]
            m5 = [r.m_5s_bps for r in p_rows if r.m_5s_bps is not None]
            ex = [r.exit_bps for r in p_rows if r.exit_bps is not None]
            pod_stats[pod] = {
                "fills": len(p_rows),
                "avg_5s_bps": round(sum(m5) / len(m5), 2) if m5 else 0.0,
                "avg_exit_bps": round(sum(ex) / len(ex), 2) if ex else 0.0,
            }

        return {
            "curve_bps": {
                "+1s": _avg("m_1s_bps"),
                "+5s": _avg("m_5s_bps"),
                "+15s": _avg("m_15s_bps"),
                "+60s": _avg("m_60s_bps"),
                "+300s": _avg("m_300s_bps"),
                "Exit": _avg("exit_bps"),
            },
            "sample_count": len(rows),
            "pod_stats": pod_stats,
            "recent_markouts": [
                {
                    "fill_id": r.fill_id,
                    "symbol": r.symbol,
                    "pod": r.pod,
                    "side": r.side,
                    "fill_price": round(r.fill_price, 5),
                    "m_1s_bps": r.m_1s_bps,
                    "m_5s_bps": r.m_5s_bps,
                    "m_15s_bps": r.m_15s_bps,
                    "m_60s_bps": r.m_60s_bps,
                    "exit_bps": r.exit_bps,
                    "shadow": r.shadow,
                }
                for r in rows[:25]
            ],
        }
