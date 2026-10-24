#!/usr/bin/env python3
"""
AEGIS-QUANT CLI Walk-Forward Strategy Lab & Deterministic Journal Replayer.

Usage:
  python3 run_backtest.py
  python3 run_backtest.py --capital 25000 --maker-bps 0.5 --taker-bps 5.5
  python3 run_backtest.py --replay-journal data/journal/events_20261022.ndjson
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from aegis.backtester import WalkForwardBacktester


async def _main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS-QUANT Walk-Forward Backtester & Journal Auditor")
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--maker-bps", type=float, default=1.0)
    parser.add_argument("--taker-bps", type=float, default=5.5)
    parser.add_argument("--meta-threshold", type=float, default=0.54)
    parser.add_argument("--leverage", type=float, default=2.0)
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--replay-journal", type=str, default="")
    args = parser.parse_args()

    bt = WalkForwardBacktester()

    if args.replay_journal:
        report = bt.verify_journal_replay(Path(args.replay_journal))
        print(json.dumps(report, indent=2))
        return

    res = await bt.run_comparison(
        initial_capital=args.capital,
        maker_fee_bps=args.maker_bps,
        taker_fee_bps=args.taker_bps,
        meta_threshold=args.meta_threshold,
        max_leverage=args.leverage,
        interval=args.interval,
    )

    a = res["aegis_stats"]
    n = res["naive_stats"]
    print("=" * 78)
    print(" AEGIS-QUANT v3.0 — OUT-OF-SAMPLE WALK-FORWARD STRATEGY LAB REPORT")
    print("=" * 78)
    print(f" Universe Tested   : {', '.join(res['meta']['symbols'])}")
    print(f" Interval / Bars   : {res['meta']['interval']} ({res['meta']['bars_tested']} bars)")
    print(f" Meta-Label Engine : {res['meta']['onnx_backend']}")
    print("-" * 78)
    print(f" {'METRIC':<28} | {'AEGIS-QUANT (NEW)':>20} | {'ORIGINAL RSI TAKER':>20}")
    print("-" * 78)
    print(f" {'Final Equity ($)':<28} | ${a['final_equity_usd']:>19,.2f} | ${n['final_equity_usd']:>19,.2f}")
    print(f" {'Net Return (%)':<28} | {a['net_return_pct']:>19.2f}% | {n['net_return_pct']:>19.2f}%")
    print(f" {'Max Drawdown (%)':<28} | -{a['max_drawdown_pct']:>18.2f}% | -{n['max_drawdown_pct']:>18.2f}%")
    print(f" {'Annualized Sharpe Ratio':<28} | {a['sharpe_ratio']:>20.2f} | {n['sharpe_ratio']:>20.2f}")
    print(f" {'Annualized Sortino Ratio':<28} | {a['sortino_ratio']:>20.2f} | {n['sortino_ratio']:>20.2f}")
    print(f" {'Win Rate (%)':<28} | {a['win_rate_pct']:>19.1f}% | {n['win_rate_pct']:>19.1f}%")
    print(f" {'Profit Factor':<28} | {a['profit_factor']:>20.2f} | {n['profit_factor']:>20.2f}")
    print(f" {'Total Completed Trades':<28} | {a['total_trades']:>20d} | {n['total_trades']:>20d}")
    print(f" {'Exchange Fees Paid ($)':<28} | ${a['total_fees_paid_usd']:>19,.2f} | ${n['total_fees_paid_usd']:>19,.2f}")
    print("-" * 78)
    print(f" Execution Friction Saved vs Taker : +${res['fee_and_slippage_saved_usd']:,.2f}")
    print(f" Toxic-Flow Adverse Cancels Saved  : {res['toxic_flow_cancels']} crashes stepped aside")
    print(f" Regime PnL Attribution ($)        : {res['regime_attribution_usd']}")
    print("=" * 78)



    # ------------------------------------------------------------------
    # v3.0: HONEST STATISTICS — read this before believing anything above
    # ------------------------------------------------------------------
    hs = res.get("honest_stats", {})
    if hs:
        ci = hs.get("bootstrap_ci_95", {})
        dsr = hs.get("deflated_sharpe", {})
        print("=" * 78)
        print(" STATISTICAL HONESTY PANEL (v3.0)")
        print("=" * 78)
        print(f" Trades                      : {ci.get('n', 0)}")
        print(f" Mean PnL per trade          : ${ci.get('mean', 0.0):+.4f}")
        print(f" 95% Bootstrap CI            : [${ci.get('lower', 0.0):+.4f}, ${ci.get('upper', 0.0):+.4f}]")
        print(f" Sharpe / Deflated threshold : {dsr.get('sharpe', 0.0):+.2f} / {dsr.get('sr0', 0.0):.2f}")
        print(f" P(true Sharpe > 0)          : {dsr.get('deflated', 0.0):.3f}  (trials={dsr.get('n_trials', 0)})")
        rb = hs.get("random_entry_benchmark", {})
        if rb:
            print(f" Random-entry control        : {rb.get('mean_pnl_bps', 0.0):+.2f} bps/trade (n={rb.get('n_trades', 0)})")
        print("-" * 78)
        print(" COST SENSITIVITY (does the edge survive worse fills?)")
        for row in hs.get("cost_sensitivity", []):
            flag = "OK  " if row.get("still_profitable") else "DEAD"
            print(f"   {row['cost_multiplier']:.0f}x costs -> ${row['total_pnl']:+.2f} "
                  f"(win {row['win_rate_pct']:.1f}%)  [{flag}]")
        print("-" * 78)
        verdict = hs.get("significance_verdict", "")
        if hs.get("is_statistically_significant"):
            print(f" VERDICT: PASSES minimum bar -> {verdict}")
            print(" NOTE: passing is not a profit guarantee. It means 'worth paper testing'.")
        else:
            print(f" VERDICT: {verdict}")
            print(" DO NOT TRADE REAL MONEY ON THIS RESULT.")
        print("=" * 78)

if __name__ == "__main__":
    asyncio.run(_main())
