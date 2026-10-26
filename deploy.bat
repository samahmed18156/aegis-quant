@echo off
REM ==========================================================================
REM  AEGIS-QUANT v3.0.7 - Windows one-click deploy (bypasses ExecutionPolicy)
REM  Double-click this file, or run:  deploy.bat
REM ==========================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo.
echo ==========================================================
echo    AEGIS-QUANT v3.0.7  -  DEPLOY TO RENDER
echo ==========================================================
echo.

REM --- Activate venv if present ---
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    echo [venv] activated
) else (
    echo [venv] no .venv found - using system Python
)

REM --- Optional PIN argument ---
set "PIN=%~1"
if "%PIN%"=="" (
    echo.
    echo Operator PIN is required for pre-flight validation.
    echo This must MATCH the AEGIS_PIN you set in the Render dashboard.
    set /p PIN="Enter AEGIS_PIN: "
)

echo.
echo ----------------------------------------------------------
echo  STEP 1/3 - Pre-flight
echo ----------------------------------------------------------
python preflight.py --pin "%PIN%"
if errorlevel 1 (
    echo.
    echo [STOP] Pre-flight failed. Fix the [FAIL] lines above.
    echo        Nothing was pushed.
    pause
    exit /b 1
)

echo.
echo ----------------------------------------------------------
echo  STEP 2/3 - Push to GitHub
echo ----------------------------------------------------------
echo This bypasses the PowerShell execution policy for THIS RUN ONLY.
echo Nothing is changed permanently on your system.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0push_cloud.ps1"
if errorlevel 1 (
    echo.
    echo [STOP] Push failed. Check:  git remote -v
    pause
    exit /b 1
)

echo.
echo ----------------------------------------------------------
echo  STEP 3/3 - Verify live deploy (waiting 180s for build)
echo ----------------------------------------------------------
timeout /t 180 /nobreak >nul
python preflight.py --url "https://aegis-quant-live-4xjk.onrender.com" --pin "%PIN%"

echo.
echo ==========================================================
echo   Dashboard: https://aegis-quant-live-4xjk.onrender.com
echo.
echo   A RED "SHADOW-ONLY" banner is EXPECTED.
echo   It means no real orders can be placed.
echo ==========================================================
pause
