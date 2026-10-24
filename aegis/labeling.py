"""
aegis/labeling.py — v3.0 Triple-Barrier Labeling
================================================
Turns real price paths into ML labels — the honest way.

Why triple-barrier?
-------------------
The old v2.x meta-labeler was trained on a HAND-WRITTEN FORMULA. It learned
whatever the formula author believed, not what the market does. This module
replaces that with labels measured from actual prices.

For each candidate signal at bar t we look forward and ask: which barrier does
price hit FIRST?

    upper barrier  = entry + target_bps   -> label 1 (win)
    lower barrier  = entry - stop_bps     -> label 0 (loss)
    time barrier   = t + max_hold_bars    -> label by sign of return at expiry

Labels are therefore causally tied to real outcomes and include the time
barrier, which prevents "wait forever until it goes green" bias.

Purge + embargo
---------------
Labels overlap in time (a label spans up to max_hold_bars). Training on
samples whose label window overlaps the test set leaks future information.
`build_dataset` returns label end-times so callers can purge properly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TripleBarrierLabel:
    index: int          # bar index of the signal
    label: int          # 1 = hit target first, 0 = hit stop / time-expiry non-positive
    end_index: int      # bar index where the label was resolved (for purging)
    exit_reason: str    # "TARGET" | "STOP" | "TIME"


def triple_barrier_labels(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    side: int,
    entry_index: int,
    entry_price: float,
    target_bps: float,
    stop_bps: float,
    max_hold_bars: int = 12,
    cost_bps: float = 2.0,
) -> Optional[TripleBarrierLabel]:
    """Label a single candidate. `side` is +1 for long, -1 for short.

    Costs are subtracted from the target threshold, so a "win" must clear
    friction — you cannot be labelled a winner by a move that only pays fees.
    """
    n = len(closes)
    if entry_index >= n - 1 or entry_price <= 0:
        return None

    eff_target_bps = target_bps + cost_bps          # must beat costs to count as a win
    if side == 1:
        upper = entry_price * (1.0 + eff_target_bps / 10_000.0)
        lower = entry_price * (1.0 - stop_bps / 10_000.0)
    else:
        upper = entry_price * (1.0 - eff_target_bps / 10_000.0)   # profit for a short
        lower = entry_price * (1.0 + stop_bps / 10_000.0)          # stop for a short

    last = min(n - 1, entry_index + max_hold_bars)
    for j in range(entry_index + 1, last + 1):
        hi, lo = float(highs[j]), float(lows[j])
        if side == 1:
            hit_stop = lo <= lower
            hit_target = hi >= upper
        else:
            hit_stop = hi >= lower
            hit_target = lo <= upper

        # If both barriers are inside the same bar we cannot know the order.
        # Fail closed: assume the STOP was hit first (pessimistic labelling).
        if hit_stop and hit_target:
            return TripleBarrierLabel(entry_index, 0, j, "STOP")
        if hit_stop:
            return TripleBarrierLabel(entry_index, 0, j, "STOP")
        if hit_target:
            return TripleBarrierLabel(entry_index, 1, j, "TARGET")

    # Time barrier expired: label by net return after costs.
    exit_px = float(closes[last])
    raw_bps = ((exit_px - entry_price) / entry_price) * 10_000.0 * side
    net_bps = raw_bps - cost_bps
    return TripleBarrierLabel(entry_index, int(net_bps > 0), last, "TIME")


def build_dataset(
    klines: Dict[str, Dict[str, np.ndarray]],
    feature_fn,
    target_bps: float = 45.0,
    stop_bps: float = 90.0,
    max_hold_bars: int = 12,
    cost_bps: float = 2.0,
    min_bars: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, y, label_end_index) from real klines using a shared feature function.

    `klines[symbol]` must contain open/high/low/close/volume arrays.
    `feature_fn(symbol, i, klines) -> (feature_vec, side) or None`
    """
    X: List[np.ndarray] = []
    y: List[int] = []
    ends: List[int] = []

    for sym, bars in klines.items():
        closes = bars["close"]
        highs = bars["high"]
        lows = bars["low"]
        for i in range(min_bars, len(closes) - max_hold_bars - 1):
            out = feature_fn(sym, i, klines)
            if not out:
                continue
            feat, side = out
            lbl = triple_barrier_labels(
                highs, lows, closes, side, i, float(closes[i]),
                target_bps=target_bps, stop_bps=stop_bps,
                max_hold_bars=max_hold_bars, cost_bps=cost_bps,
            )
            if lbl is None:
                continue
            X.append(np.asarray(feat, dtype=np.float32))
            y.append(lbl.label)
            ends.append(lbl.end_index)

    if not X:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    return np.vstack(X), np.asarray(y, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def purged_split_by_label_end(
    label_end_idx: np.ndarray,
    n_splits: int = 5,
    embargo_bars: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Purged k-fold that splits by LABEL RESOLUTION TIME, not by row order.

    A sample belongs to the test fold only if its whole label window ends before
    the fold's train region begins (plus embargo). This is the correct way to
    avoid leakage with overlapping labels.
    """
    n = len(label_end_idx)
    if n < n_splits * 3:
        return []
    order = np.argsort(label_end_idx)
    fold_size = n // n_splits
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        lo = k * fold_size
        hi = n if k == n_splits - 1 else (k + 1) * fold_size
        test_idx = order[lo:hi]
        boundary = int(label_end_idx[order[hi - 1]]) if hi > lo else 0
        train_idx = order[label_end_idx[order] < (boundary - embargo_bars)]
        train_idx = np.setdiff1d(train_idx, test_idx)
        if train_idx.size < 10 or test_idx.size < 5:
            continue
        splits.append((train_idx, test_idx))
    return splits
