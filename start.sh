#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo " AEGIS-QUANT v2.0 — Setup & Live Cockpit Launcher"
echo "============================================================"

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating local Python virtual environment (.venv)..."
  python3 -m venv .venv
fi

source .venv/bin/activate
echo "[2/3] Installing / verifying dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  chmod 600 .env
  echo "Created .env from template (default mode: PAPER_LIVE — Zero Real-Money Risk)."
fi

echo "[3/3] Starting AEGIS-QUANT Engine + Sentinel Watchdog on http://localhost:8080 ..."
python3 run_cockpit.py
