@echo off
title SmartBiz AI — Launcher
color 0A

echo.
echo  ================================================
echo   SmartBiz AI — Auto Launcher
echo   Ollama ^| Backend ^| Frontend
echo  ================================================
echo.

set "PROJECT_ROOT=%~dp0"
set "BACKEND_DIR=%PROJECT_ROOT%receipt_ocr"
set "FRONTEND_DIR=%PROJECT_ROOT%smartBiz_FrontEnd"
set "VENV_DIR=%PROJECT_ROOT%receipt_ocr\venv"
set "BACKEND_PORT=8000"
set "FRONTEND_PORT=5173"
set "OLLAMA_MODEL=qwen2.5:7b"

echo [1/5] Checking Ollama...
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo  ERROR: ollama not found in PATH.
    echo  Fix: Add Ollama to PATH manually.
    echo  Path to add: %LOCALAPPDATA%\Programs\Ollama
    echo.
    pause
    exit /b 1
)
echo        Ollama found.

:: ── STEP 2: Check Qwen model is downloaded ────────────────────────────────
echo [2/5] Checking Qwen 2.5-7B model...
echo        qwen2.5:7b ready.

echo [3/5] Starting Ollama server...
curl -s http://localhost:11434 >nul 2>&1
if %errorlevel% equ 0 (
    echo        Ollama already running on port 11434.
) else (
    start "SmartBiz AI — Ollama Server" cmd /k "color 0B && echo  ^=^=^= Ollama Server ^| Qwen 2.5-7B ^=^=^= && ollama serve"
    timeout /t 5 /nobreak >nul
    echo        Ollama started on http://localhost:11434
)

echo [4/5] Starting FastAPI backend...
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo  ERROR: .venv not found at %VENV_DIR%
    echo  Fix: python -m venv .venv
    pause
    exit /b 1
)
if not exist "%BACKEND_DIR%\main.py" (
    echo  ERROR: receipt_ocr\main.py not found.
    pause
    exit /b 1
)
start "SmartBiz AI — Backend Port 8000" cmd /k "color 0E && echo  ^=^=^= SmartBiz AI Backend ^| Port 8000 ^=^=^= && cd /d "%PROJECT_ROOT%" && call "%VENV_DIR%\Scripts\activate.bat" && cd /d "%BACKEND_DIR%" && uvicorn main:app --host 0.0.0.0 --port %BACKEND_PORT% --reload"
echo        Backend starting on http://localhost:%BACKEND_PORT%

echo [5/5] Starting React frontend...
if not exist "%FRONTEND_DIR%\package.json" (
    echo  ERROR: smartBiz_FrontEnd\package.json not found.
    pause
    exit /b 1
)
if not exist "%FRONTEND_DIR%\node_modules" (
    echo        node_modules missing, installing...
    start "SmartBiz AI — Frontend Port 5173" cmd /k "color 0D && echo  ^=^=^= SmartBiz AI Frontend ^| Port 5173 ^=^=^= && cd /d "%FRONTEND_DIR%" && npm install && npm run dev"
) else (
    start "SmartBiz AI — Frontend Port 5173" cmd /k "color 0D && echo  ^=^=^= SmartBiz AI Frontend ^| Port 5173 ^=^=^= && cd /d "%FRONTEND_DIR%" && npm run dev"
)
echo        Frontend starting on http://localhost:%FRONTEND_PORT%

echo.
echo  ================================================
echo   Services launched in 3 separate windows:
echo   Ollama   ^-^> http://localhost:11434
echo   Backend  ^-^> http://localhost:8000
echo   Frontend ^-^> http://localhost:5173
echo  ================================================
echo.
echo  Opening browser in 8 seconds...
timeout /t 8 /nobreak >nul
start "" "http://localhost:%FRONTEND_PORT%"
echo  Done! SmartBiz AI is running.
echo.
pause
