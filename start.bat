@echo off
REM AEGIS-QUANT v3.0 launcher
cd /d "%~dp0"

if not exist "models\meta_labeler_meta.json" (
  echo ======================================================================
  echo  WARNING: no trained model found.
  echo  The bot will run SHADOW-ONLY ^(no real orders^) until you run:
  echo      python train_meta.py --months 6
  echo ======================================================================
)

python run_cockpit.py
pause
