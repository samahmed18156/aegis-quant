"""
aegis/monitor.py — v3.0 Live-vs-Backtest Drift Monitor + Data Recorder
======================================================================
CUSUM drift monitor (7.1)
    Watches realized trade PnL against the backtest's expected distribution.
    When live expectancy falls outside the backtest confidence band, it raises
    a flag and the engine auto-routes that pod to shadow (no real money).

Data recorder (7.2)
    Appends real L2/trade/funding observations to a rotating JSONL file so
    future training uses genuine microstructure data instead of a formula.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class CusumState:
    """Two-sided CUSUM on standardized trade PnL.

    S+ accumulates evidence that live expectancy is BETTER than expected;
    S- accumulates evidence it is WORSE. If S- crosses the threshold we are
    running on a broken edge and must stop risking capital.
    """
    target: float = 0.0          # expected PnL per trade (from backtest)
    scale: float = 1.0           # expected dispersion (from backtest)
    drift: float = 0.5           # allowance in sigma units (ignore small noise)
    threshold: float = 5.0       # decision boundary in sigma units
    s_pos: float = 0.0
    s_neg: float = 0.0
    n: int = 0
    triggered_neg: bool = False
    triggered_pos: bool = False

    def update(self, pnl: float) -> None:
        if self.scale <= 1e-9:
            return
        z = (pnl - self.target) / self.scale
        self.s_pos = max(0.0, self.s_pos + z - self.drift)
        self.s_neg = max(0.0, self.s_neg - z - self.drift)
        self.n += 1
        if self.s_neg >= self.threshold:
            self.triggered_neg = True
        if self.s_pos >= self.threshold:
            self.triggered_pos = True

    def reset(self) -> None:
        self.s_pos = 0.0
        self.s_neg = 0.0
        self.triggered_neg = False
        self.triggered_pos = False

    def as_dict(self) -> Dict[str, float]:
        return {
            "s_pos": round(self.s_pos, 3),
            "s_neg": round(self.s_neg, 3),
            "n": self.n,
            "threshold": self.threshold,
            "degraded": self.triggered_neg,
            "improved": self.triggered_pos,
        }


class DriftMonitor:
    """Per-pod CUSUM drift detector fed by closed trades."""

    def __init__(self, backtest_stats_path: Optional[Path] = None) -> None:
        self.states: Dict[str, CusumState] = {}
        self.backtest_stats_path = backtest_stats_path
        self.backtest_expectancy: Dict[str, Dict[str, float]] = {}
        self.degraded_pods: List[str] = []
        self._load_backtest_stats()

    def _load_backtest_stats(self) -> None:
        if self.backtest_stats_path and self.backtest_stats_path.exists():
            try:
                data = json.loads(self.backtest_stats_path.read_text(encoding="utf-8"))
                self.backtest_expectancy = data.get("pod_expectancy", {})
            except Exception:
                self.backtest_expectancy = {}

    def set_benchmark(self, pod: str, mean_pnl: float, std_pnl: float) -> None:
        self.backtest_expectancy[pod] = {"mean_pnl": mean_pnl, "std_pnl": max(std_pnl, 1e-6)}

    def _state(self, pod: str) -> CusumState:
        if pod not in self.states:
            bench = self.backtest_expectancy.get(pod, {})
            self.states[pod] = CusumState(
                target=float(bench.get("mean_pnl", 0.0)),
                scale=float(bench.get("std_pnl", 1.0)) or 1.0,
            )
        return self.states[pod]

    def on_trade_closed(self, pod: str, net_pnl_usd: float) -> bool:
        """Returns True if this trade pushed the pod into DEGRADED state."""
        st = self._state(pod)
        st.update(net_pnl_usd)
        if st.triggered_neg and pod not in self.degraded_pods:
            self.degraded_pods.append(pod)
            return True
        return False

    def is_degraded(self, pod: str) -> bool:
        return pod in self.degraded_pods

    def reset_pod(self, pod: str) -> None:
        if pod in self.states:
            self.states[pod].reset()
        if pod in self.degraded_pods:
            self.degraded_pods.remove(pod)

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {pod: st.as_dict() for pod, st in self.states.items()}


class MarketDataRecorder:
    """v3.0 (7.2): records REAL microstructure data for future offline training.

    Writes newline-delimited JSON, one record per snapshot tick. Rotates by size.
    Disabled by default (AEGIS_RECORD_DATA=1 to enable) — recording everything
    forever would fill the free-tier disk.
    """

    def __init__(self, out_dir: Path, enabled: bool = False, max_bytes: int = 32 * 1024 * 1024) -> None:
        self.out_dir = out_dir
        self.enabled = enabled
        self.max_bytes = max_bytes
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.records_written: int = 0
        self._current: Optional[Path] = None
        self._fh = None

    def _open_next(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
        idx = len(list(self.out_dir.glob("market_*.jsonl")))
        self._current = self.out_dir / f"market_{idx:04d}.jsonl"
        self._fh = open(self._current, "a", encoding="utf-8")

    def record(self, slots_snapshot: List[Dict[str, float]]) -> None:
        if not self.enabled:
            return
        if self._fh is None:
            self._open_next()
        try:
            if self._current and self._current.stat().st_size > self.max_bytes:
                self._open_next()
            assert self._fh is not None
            self._fh.write(json.dumps({"ts": round(time.time(), 3), "slots": slots_snapshot}) + "\n")
            self.records_written += 1
            if self.records_written % 50 == 0:
                self._fh.flush()
        except Exception:
            pass

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None


def expectancy_calculator(
    mean_trade_bps: float,
    win_rate_pct: float,
    trades_per_day: float,
    equity_usd: float,
    risk_per_trade_pct: float = 0.18,
    round_trip_cost_bps: float = 4.0,
) -> Dict[str, float]:
    """v3.0 (7.5): honest expected $/day after costs, for the operator's capital.

    Deliberately conservative: uses the LOWER-bound style inputs the caller
    supplies, and reports the micro-account friction warning.
    """
    net_bps = mean_trade_bps - round_trip_cost_bps
    notional_per_trade = equity_usd * risk_per_trade_pct
    pnl_per_trade = notional_per_trade * (net_bps / 10_000.0)
    per_day = pnl_per_trade * trades_per_day
    per_month = per_day * 30.0
    return {
        "equity_usd": round(equity_usd, 2),
        "notional_per_trade_usd": round(notional_per_trade, 2),
        "net_edge_bps_after_cost": round(net_bps, 2),
        "expected_pnl_per_trade_usd": round(pnl_per_trade, 4),
        "expected_pnl_per_day_usd": round(per_day, 4),
        "expected_pnl_per_month_usd": round(per_month, 2),
        "win_rate_pct": round(win_rate_pct, 2),
        "micro_account_warning": bool(equity_usd < 500.0 and abs(per_month) < 5.0),
        "warning_text": (
            "Micro account: exchange minimums and fixed fees dominate. Expected profit is "
            "statistically indistinguishable from noise at this size."
            if equity_usd < 500.0
            else ""
        ),
    }
