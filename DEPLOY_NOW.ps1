# ============================================================================
#  AEGIS-QUANT v3.0.3 - One-Command Deploy to Render
#
#  If PowerShell blocks this with "not digitally signed", run instead:
#      powershell -ExecutionPolicy Bypass -File .\DEPLOY_NOW.ps1
#  ...or simply double-click  deploy.bat  (easiest).
#
#  Run from the project folder:  .\DEPLOY_NOW.ps1
# ============================================================================
$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "   AEGIS-QUANT v3.0.3  ->  RENDER DEPLOY" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

# --- Step 1: PIN ------------------------------------------------------------
Write-Host "STEP 1 of 4  -  Operator PIN" -ForegroundColor Yellow
Write-Host "v3.0 will REFUSE TO BOOT on Render without a strong PIN." -ForegroundColor Gray
Write-Host "Rules: 8+ characters, at least one letter AND one digit." -ForegroundColor Gray
Write-Host ""
Write-Host "Before continuing, set AEGIS_PIN in the Render dashboard:" -ForegroundColor White
Write-Host "  Render -> your service -> Environment -> AEGIS_PIN -> edit -> save" -ForegroundColor Gray
Write-Host ""

do {
    $pin = Read-Host "Paste the SAME PIN you set on Render"
    $ok = $true
    if ($pin.Length -lt 8) { Write-Host "  Too short (need 8+)." -ForegroundColor Red; $ok = $false }
    elseif ($pin -notmatch '[A-Za-z]') { Write-Host "  Needs at least one letter." -ForegroundColor Red; $ok = $false }
    elseif ($pin -notmatch '[0-9]') { Write-Host "  Needs at least one digit." -ForegroundColor Red; $ok = $false }
    elseif ($pin -in @('2468','12345678','00000000','password')) { Write-Host "  That is a common default." -ForegroundColor Red; $ok = $false }
} while (-not $ok)

# --- Step 2: Pre-flight -----------------------------------------------------
Write-Host ""
Write-Host "STEP 2 of 4  -  Pre-flight check" -ForegroundColor Yellow
python preflight.py --pin $pin
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Pre-flight FAILED. Fix the [FAIL] items above before deploying." -ForegroundColor Red
    exit 1
}

# --- Step 3: Push -----------------------------------------------------------
Write-Host ""
Write-Host "STEP 3 of 4  -  Push to GitHub (Render auto-deploys)" -ForegroundColor Yellow
Write-Host ""
$go = Read-Host "Push now? (y/n)"
if ($go -ne 'y') { Write-Host "Cancelled. Nothing was pushed." -ForegroundColor Yellow; exit 0 }

.\push_cloud.ps1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Push failed. Check git remotes (git remote -v)." -ForegroundColor Red
    exit 1
}

# --- Step 4: Verify ---------------------------------------------------------
Write-Host ""
Write-Host "STEP 4 of 4  -  Verify the live deploy" -ForegroundColor Yellow
Write-Host "Render needs ~2-4 minutes to build. Waiting 180 seconds..." -ForegroundColor Gray
Start-Sleep -Seconds 180

python preflight.py --url "https://aegis-quant-live-4xjk.onrender.com" --pin $pin

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Open the dashboard:" -ForegroundColor White
Write-Host "  https://aegis-quant-live-4xjk.onrender.com" -ForegroundColor Green
Write-Host ""
Write-Host "  A RED 'SHADOW-ONLY' banner is EXPECTED and correct." -ForegroundColor Yellow
Write-Host "  It means no real orders can be placed. That is the point." -ForegroundColor Gray
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""
