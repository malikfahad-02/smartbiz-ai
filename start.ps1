# SmartBiz AI — PowerShell Auto Launcher
$Host.UI.RawUI.WindowTitle = "SmartBiz AI Launcher"
function Write-Step { param($n,$t) Write-Host "[$n/5] " -NoNewline; Write-Host $t -ForegroundColor Yellow }
function Write-OK   { param($t)    Write-Host "       $t" -ForegroundColor Green }
function Write-Fail { param($t)    Write-Host "  ERROR: $t" -ForegroundColor Red }

$Root        = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir  = Join-Path $Root "receipt_ocr"
$FrontendDir = Join-Path $Root "smartBiz_FrontEnd"
$VenvDir     = Join-Path $Root "receipt_ocr\venv"
$BPort       = 8000
$FPort       = 5173
$Model       = "qwen2.5:7b"

Write-Host ""
Write-Host "  ================================================" -ForegroundColor Cyan
Write-Host "   SmartBiz AI — Auto Launcher" -ForegroundColor Cyan
Write-Host "   Ollama | Backend | Frontend" -ForegroundColor Cyan
Write-Host "  ================================================" -ForegroundColor Cyan
Write-Host ""

# 1 — Ollama check
Write-Step 1 "Checking Ollama..."
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Fail "ollama not found. Add to PATH: $env:LOCALAPPDATA\Programs\Ollama"
    Read-Host "Press Enter to exit"; exit 1
}
Write-OK "Ollama found."

# 2 — Model check
Write-Step 2 "Checking Qwen 2.5-7B..."
if ((ollama list 2>$null) -notmatch "qwen2\.5") {
    Write-Host "  Downloading Qwen 2.5-7B (~4.4 GB) — one time only..." -ForegroundColor Yellow
    ollama pull $Model
    if ($LASTEXITCODE -ne 0) { Write-Fail "Download failed."; Read-Host; exit 1 }
}
Write-OK "Qwen 2.5-7B ready."

# 3 — Ollama server
Write-Step 3 "Starting Ollama server..."
try {
    Invoke-WebRequest -Uri "http://localhost:11434" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop | Out-Null
    Write-OK "Ollama already running on port 11434."
} catch {
    Start-Process powershell -ArgumentList "-NoExit","-Command",
        "`$Host.UI.RawUI.WindowTitle='SmartBiz AI — Ollama';Write-Host '=== Ollama Server | Qwen 2.5-7B ===' -f Cyan;ollama serve"
    Start-Sleep 5
    Write-OK "Ollama started on http://localhost:11434"
}

# 4 — Backend
Write-Step 4 "Starting FastAPI backend..."
if (-not (Test-Path "$VenvDir\Scripts\Activate.ps1")) {
    Write-Fail "Virtual env not found at $VenvDir"; Read-Host; exit 1
}
if (-not (Test-Path "$BackendDir\main.py")) {
    Write-Fail "receipt_ocr\main.py not found"; Read-Host; exit 1
}
Start-Process powershell -ArgumentList "-NoExit","-Command",
    "`$Host.UI.RawUI.WindowTitle='SmartBiz AI — Backend $BPort';
    Write-Host '=== SmartBiz AI Backend | Port $BPort ===' -f Yellow;
    Set-Location '$Root';
    & '$VenvDir\Scripts\Activate.ps1';
    Set-Location '$BackendDir';
    uvicorn main:app --host 0.0.0.0 --port $BPort --reload"
Write-OK "Backend starting on http://localhost:$BPort"

# 5 — Frontend
Write-Step 5 "Starting React frontend..."
if (-not (Test-Path "$FrontendDir\package.json")) {
    Write-Fail "smartBiz_FrontEnd\package.json not found"; Read-Host; exit 1
}
$installCmd = if (-not (Test-Path "$FrontendDir\node_modules")) { "npm install; " } else { "" }
Start-Process powershell -ArgumentList "-NoExit","-Command",
    "`$Host.UI.RawUI.WindowTitle='SmartBiz AI — Frontend $FPort';
    Write-Host '=== SmartBiz AI Frontend | Port $FPort ===' -f Magenta;
    Set-Location '$FrontendDir';
    ${installCmd}npm run dev"
Write-OK "Frontend starting on http://localhost:$FPort"

Write-Host ""
Write-Host "  ================================================" -ForegroundColor Cyan
Write-Host "  Ollama   -> http://localhost:11434" -ForegroundColor Cyan
Write-Host "  Backend  -> http://localhost:$BPort" -ForegroundColor Yellow
Write-Host "  Frontend -> http://localhost:$FPort" -ForegroundColor Green
Write-Host "  ================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Opening browser in 8 seconds..." -ForegroundColor Yellow
Start-Sleep 8
Start-Process "http://localhost:$FPort"
Write-Host "  SmartBiz AI is running!" -ForegroundColor Green
Write-Host ""
Read-Host "  Press Enter to close this launcher"
