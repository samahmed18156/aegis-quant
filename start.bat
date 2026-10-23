@echo off
echo ============================================================
echo  AEGIS-QUANT v2.0 - Windows Setup ^& Live Cockpit Launcher
echo ============================================================

if not exist ".venv" (
    echo [1/3] Creating local Python virtual environment ^(.venv^)...
    python -m venv .venv
)

call .venv\Scripts\activate
echo [2/3] Installing / verifying dependencies...
pip install -q --upgrade pip
pip install -q -r requirements.txt

if not exist ".env" (
    copy .env.example .env >nul
    echo Created .env from template ^(default mode: PAPER_LIVE - Zero Real-Money Risk^).
)

echo [3/3] Starting AEGIS-QUANT Engine + Sentinel Watchdog on http://localhost:8080 ...
python run_cockpit.py
pause
