#!/usr/bin/env bash
# AEGIS-QUANT v3.0 launcher
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f models/meta_labeler_meta.json ]; then
  echo "======================================================================"
  echo " WARNING: no trained model found."
  echo " The bot will run SHADOW-ONLY (no real orders) until you run:"
  echo "     python train_meta.py --months 6"
  echo "======================================================================"
fi

if [ "${AEGIS_HOST:-127.0.0.1}" = "0.0.0.0" ] && [ -z "${AEGIS_PIN:-}" ]; then
  echo "ERROR: AEGIS_HOST=0.0.0.0 requires AEGIS_PIN (8+ chars, letter + digit)."
  exit 1
fi

exec python run_cockpit.py
