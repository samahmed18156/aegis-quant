"""
aegis/stats.py — v3.0 Honest Statistics
=======================================
Every number in this module exists to make it HARDER to fool yourself.

Contents:
  * bootstrap_ci            — confidence interval on mean trade PnL
  * deflated_sharpe_ratio   — Sharpe penalised for the number of trials you ran
  * probabilistic_sharpe    — P(true SR > 0) given track record length + skew + kurtosis
  * purged_kfold_splits     — walk-forward CV with purge + embargo (no leakage)
  * cost_sensitivity        — rerun PnL under 1x / 2x fees and slippage
  * significance_flag       — the blunt "NOT STATISTICALLY SIGNIFICANT" verdict
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------
# Confidence intervals
# ----------------------------------------------------------------------
def bootstrap_ci(
    samples: Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 7,
) -> Dict[str, float]:
    """Percentile bootstrap confidence interval for the MEAN of trade PnLs.

    Returns mean, lower, upper. If the interval spans 0, the edge is not
    distinguishable from noise at this sample size.
    """
    arr = np.asarray(list(samples), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "lower": 0.0, "upper": 0.0, "n": 0}
    if arr.size == 1:
        return {"mean": float(arr[0]), "lower": float(arr[0]), "upper": float(arr[0]), "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, (1.0 - ci) / 2.0 * 100.0))
    hi = float(np.percentile(means, (1.0 + ci) / 2.0 * 100.0))
    return {"mean": float(arr.mean()), "lower": lo, "upper": hi, "n": int(arr.size)}


# ----------------------------------------------------------------------
# Sharpe, and why a Sharpe number alone is a lie
# ----------------------------------------------------------------------
def _sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    if returns.size < 2:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(returns)) / sd * math.sqrt(periods_per_year)


def probabilistic_sharpe_ratio(
    returns: Sequence[float],
    benchmark_sr: float = 0.0,
    periods_per_year: float = 365.0 * 96.0,
) -> float:
    """P(true Sharpe > benchmark) accounting for skew/kurtosis (Bailey & López de Prado)."""
    r = np.asarray(list(returns), dtype=np.float64)
    n = r.size
    if n < 3:
        return 0.0
    sr = _sharpe(r, periods_per_year)
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    skew = float(((r - r.mean()) ** 3).mean() / (sd ** 3))
    kurt = float(((r - r.mean()) ** 4).mean() / (sd ** 4))
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    z = (sr - benchmark_sr) * math.sqrt(n - 1) / denom
    return float(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))


def deflated_sharpe_ratio(
    returns: Sequence[float],
    n_trials: int,
    periods_per_year: float = 365.0 * 96.0,
) -> Dict[str, float]:
    """Deflated Sharpe: penalises the fact that you tried N configurations.

    If you test 50 variants and keep the best, its Sharpe must clear a much
    higher bar to be believable. n_trials should be the number of strategies /
    parameter sets you actually evaluated.
    """
    r = np.asarray(list(returns), dtype=np.float64)
    if r.size < 3:
        return {"sharpe": 0.0, "sr0": 0.0, "deflated": 0.0, "n_trials": n_trials}
    sr = _sharpe(r, periods_per_year)
    # Expected max Sharpe from N independent trials of pure noise (Gumbel approx).
    N = max(2, int(n_trials))
    gamma = 0.5772156649
    sr0 = math.sqrt(2.0 * math.log(N)) - (math.log(math.log(N)) + math.log(4.0 * math.pi)) / (2.0 * math.sqrt(2.0 * math.log(N)))
    sr0 *= 1.0 / math.sqrt(max(1.0, periods_per_year / 252.0))  # scale to bar-frequency units
    psr = probabilistic_sharpe_ratio(r, benchmark_sr=sr0, periods_per_year=periods_per_year)
    return {"sharpe": round(sr, 4), "sr0": round(sr0, 4), "deflated": round(psr, 4), "n_trials": N}


# ----------------------------------------------------------------------
# Purged K-Fold with embargo
# ----------------------------------------------------------------------
def purged_kfold_splits(
    n_samples: int,
    n_splits: int = 5,
    purge: int = 10,
    embargo: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Contiguous k-fold splits with purge + embargo between train and test.

    Why: financial labels overlap in time (a triple-barrier label spans many
    bars). If a test sample sits adjacent to a train sample, information leaks
    and CV scores are optimistic. Purge removes adjacent samples; embargo
    removes a further block after each test fold.
    """
    if n_samples <= n_splits + 2 * purge:
        return []
    fold = n_samples // n_splits
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        test_start = k * fold
        test_end = n_samples if k == n_splits - 1 else (k + 1) * fold
        test_idx = np.arange(test_start, test_end)

        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_start:test_end] = False
        # purge immediately before/after the test block
        train_mask[max(0, test_start - purge):test_start] = False
        train_mask[test_end:min(n_samples, test_end + purge)] = False
        # embargo after the test block
        train_mask[min(n_samples, test_end + purge):min(n_samples, test_end + purge + embargo)] = False
        train_idx = np.flatnonzero(train_mask)
        if train_idx.size == 0 or test_idx.size == 0:
            continue
        splits.append((train_idx, test_idx))
    return splits


# ----------------------------------------------------------------------
# Cost sensitivity
# ----------------------------------------------------------------------
def cost_sensitivity(
    trade_pnls: Sequence[float],
    turnover_per_trade: Sequence[float],
    base_cost_bps: float,
    multipliers: Sequence[float] = (1.0, 2.0, 3.0),
) -> List[Dict[str, float]]:
    """Re-derive net PnL when fees/slippage are scaled up.

    A strategy that only works at 1x cost is not a strategy, it is a
    fee-tier arbitrage that will disappear the moment conditions change.
    """
    pnls = np.asarray(list(trade_pnls), dtype=np.float64)
    turnover = np.asarray(list(turnover_per_trade), dtype=np.float64)
    if pnls.size == 0:
        return []
    if turnover.size != pnls.size:
        turnover = np.full_like(pnls, float(np.mean(turnover)) if turnover.size else 0.0)
    base_cost = turnover * (base_cost_bps / 10_000.0)
    gross = pnls + base_cost  # back out the cost that was already charged
    out: List[Dict[str, float]] = []
    for m in multipliers:
        net = gross - base_cost * float(m)
        out.append(
            {
                "cost_multiplier": float(m),
                "total_pnl": round(float(net.sum()), 4),
                "mean_pnl": round(float(net.mean()), 6),
                "win_rate_pct": round(float((net > 0).mean() * 100.0), 2),
                "still_profitable": bool(net.sum() > 0),
            }
        )
    return out


# ----------------------------------------------------------------------
# The blunt verdict
# ----------------------------------------------------------------------
def significance_flag(
    trade_pnls: Sequence[float],
    ci: Dict[str, float],
    n_trades: int,
    min_trades: int = 100,
    dsr: float = 0.0,
) -> Tuple[bool, str]:
    """Returns (is_significant, human_reason). Default is NOT significant."""
    reasons: List[str] = []
    if n_trades < min_trades:
        reasons.append(f"only {n_trades} trades (< {min_trades} required)")
    if ci.get("lower", 0.0) <= 0.0:
        reasons.append("95% CI on mean PnL includes zero")
    if dsr and dsr < 0.90:
        reasons.append(f"deflated Sharpe probability {dsr:.2f} < 0.90")
    if reasons:
        return False, "NOT STATISTICALLY SIGNIFICANT: " + "; ".join(reasons)
    return True, "PASSES minimum statistical bar (still not a profit guarantee)"


def random_entry_benchmark(
    returns_matrix: np.ndarray,
    n_trades: int,
    hold_bars: int,
    seed: int = 11,
) -> Dict[str, float]:
    """Random-entry control: if our strategy cannot beat coin-flip entries, it has no edge."""
    rng = np.random.default_rng(seed)
    n_bars, n_assets = returns_matrix.shape
    if n_bars <= hold_bars + 2 or n_assets == 0:
        return {"mean_pnl_bps": 0.0, "n_trades": 0}
    pnls = []
    for _ in range(int(n_trades)):
        a = int(rng.integers(0, n_assets))
        t = int(rng.integers(hold_bars, n_bars - 1))
        side = 1.0 if rng.random() > 0.5 else -1.0
        fwd = (returns_matrix[t, a] - returns_matrix[t - hold_bars, a]) * 10_000.0
        pnls.append(side * fwd)
    arr = np.asarray(pnls, dtype=np.float64)
    return {"mean_pnl_bps": round(float(arr.mean()), 3), "std_bps": round(float(arr.std()), 3), "n_trades": int(arr.size)}
