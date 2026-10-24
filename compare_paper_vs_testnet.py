#!/usr/bin/env python3
"""
compare_paper_vs_testnet.py — AEGIS-QUANT v3.0 Calibration Tool
==============================================================
Compares what PAPER mode *pretended* happened against what TESTNET *actually*
did, so you can calibrate the paper fill model instead of trusting it.

How to use
----------
1. Run the bot in PAPER_LIVE for a while; it writes  data/paper_runs/*.jsonl
   (via `--export` below, or copy the closed_trades from /api/state).
2. Run the bot in TESTNET for a comparable period, export the same way.
3. Point this script at both files.

    python compare_paper_vs_testnet.py --paper data/paper_runs/x.jsonl \
                                       --testnet data/testnet_runs/y.jsonl

Reports:
  * fill rate  (orders submitted -> orders filled)
  * mean slippage bps on entries and exits
  * mean time-to-fill
  * the suggested adjustment to the paper model's latency/penetration knobs

The point is NOT to make paper look good. It is to find the gap and shrink it.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Dict, List, Optional


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def summarize(rows: List[dict], label: str) -> Dict[str, float]:
    fills = [r for r in rows if r.get("event") in ("FILL", "CONFIRMED_FILL", "trade")]
    orders = [r for r in rows if r.get("event") in ("ORDER", "EMS_MAKER_POSTED", "order")]
    slips = [float(r.get("slippage_bps", 0.0)) for r in fills if "slippage_bps" in r]
    ttfs = [float(r.get("time_to_fill_sec", 0.0)) for r in fills if "time_to_fill_sec" in r]
    maker = sum(1 for r in fills if str(r.get("liquidity", "")).upper() == "MAKER")

    out = {
        "orders": len(orders),
        "fills": len(fills),
        "fill_rate_pct": round(len(fills) / max(len(orders), 1) * 100.0, 2) if orders else 0.0,
        "maker_ratio_pct": round(maker / max(len(fills), 1) * 100.0, 2) if fills else 0.0,
        "mean_slippage_bps": round(st.mean(slips), 3) if slips else 0.0,
        "mean_time_to_fill_sec": round(st.mean(ttfs), 2) if ttfs else 0.0,
        "n_slippage_samples": len(slips),
    }
    print(f"\n[{label}]")
    for k, v in out.items():
        print(f"  {k:24s} {v}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare paper vs testnet execution quality.")
    ap.add_argument("--paper", type=Path, required=True)
    ap.add_argument("--testnet", type=Path, required=True)
    args = ap.parse_args()

    paper_rows = load_jsonl(args.paper)
    test_rows = load_jsonl(args.testnet)
    if not paper_rows or not test_rows:
        print("ERROR: one or both files are empty or missing.")
        print(f"  paper:   {args.paper} ({len(paper_rows)} rows)")
        print(f"  testnet: {args.testnet} ({len(test_rows)} rows)")
        return 1

    print("=" * 66)
    print(" AEGIS-QUANT v3.0 — PAPER vs TESTNET Execution Gap")
    print("=" * 66)

    p = summarize(paper_rows, "PAPER")
    t = summarize(test_rows, "TESTNET")

    print("\n" + "=" * 66)
    print(" GAP ANALYSIS")
    print("=" * 66)

    fill_gap = t["fill_rate_pct"] - p["fill_rate_pct"]
    slip_gap = t["mean_slippage_bps"] - p["mean_slippage_bps"]
    ttf_gap = t["mean_time_to_fill_sec"] - p["mean_time_to_fill_sec"]

    print(f"  Fill-rate gap     : {fill_gap:+.2f} pp  (testnet minus paper)")
    print(f"  Slippage gap      : {slip_gap:+.3f} bps")
    print(f"  Time-to-fill gap  : {ttf_gap:+.2f} s")

    print("\n  RECOMMENDED PAPER-MODEL CALIBRATION")
    if fill_gap < -10.0:
        print(f"    * Paper over-fills by {-fill_gap:.1f} pp. Raise `paper_fill_penetration_bps`")
        print(f"      from 0.4 to ~{0.4 + abs(fill_gap)/10.0:.2f} and increase `paper_latency_sec`.")
    elif fill_gap > 10.0:
        print("    * Paper under-fills. Lower the penetration requirement slightly.")
    else:
        print("    * Fill rates are consistent (within 10 pp). No change needed.")

    if slip_gap > 1.0:
        print(f"    * Testnet slippage is {slip_gap:+.2f} bps worse. Increase the friction gate's")
        print(f"      slippage haircut by ~{slip_gap:.2f} bps (aegis/risk.py).")
    else:
        print("    * Slippage assumptions look defensible.")

    print("\n  Bottom line: paper results are only as good as this calibration.")
    print("  Never size real capital off paper numbers alone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
