param(
    [Parameter(Mandatory = $false)]
    [string]$RepoUrl = ""
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "  AEGIS-QUANT v3.0 - 1-Command GitHub Cloud Pusher    " -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Git is not installed yet! Install it fast by running:" -ForegroundColor Red
    Write-Host "        winget install --id Git.Git -e --source winget" -ForegroundColor Yellow
    exit 1
}

$gitName = git config --global user.name
if (-not $gitName) {
    git config --global user.name "AegisQuantOperator"
}
$gitEmail = git config --global user.email
if (-not $gitEmail) {
    git config --global user.email "operator@aegis-quant.local"
}

if (-not (Test-Path ".git")) {
    git init | Out-Null
}
git branch -M main

if (-not $RepoUrl) {
    $existing = ""
    try { $existing = git remote get-url origin 2>$null } catch {}
    if ($existing) {
        $RepoUrl = $existing
    } else {
        Write-Host ""
        $RepoUrl = Read-Host "Paste your empty GitHub Repository URL (e.g. https://github.com/YOURNAME/aegis-quant.git)"
    }
}

$RepoUrl = $RepoUrl.Trim()
if (-not $RepoUrl) {
    Write-Host "[ERROR] No GitHub Repository URL entered." -ForegroundColor Red
    exit 1
}

try { git remote remove origin 2>$null } catch {}
git remote add origin $RepoUrl

git add -A
$status = git status --porcelain
if ($status) {
    git commit -m "Deploy AEGIS-QUANT v3.0 - Honest Fail-Closed Release (no synthetic model, no lookahead)"
}

Write-Host "[PUSHING] Uploading clean codebase to GitHub ($RepoUrl)..." -ForegroundColor Green
git push -u origin main --force

Write-Host ""
Write-Host "✅ PUSH COMPLETE! Now open https://dashboard.render.com -> New + -> Blueprint -> Pick your repo!" -ForegroundColor Green
