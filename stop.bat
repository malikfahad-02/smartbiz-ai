@echo off
title SmartBiz AI — Stop All Services
color 0C
echo.
echo  ================================================
echo   SmartBiz AI — Stopping All Services
echo  ================================================
echo.
echo  Stopping backend (uvicorn / python)...
taskkill /F /IM "python.exe" /T >nul 2>&1
taskkill /F /IM "uvicorn.exe" /T >nul 2>&1
echo  Done.
echo  Stopping frontend (node / vite)...
taskkill /F /IM "node.exe" /T >nul 2>&1
echo  Done.
echo  Stopping Ollama server...
taskkill /F /IM "ollama.exe" /T >nul 2>&1
echo  Done.
echo.
echo  All SmartBiz AI services stopped.
echo.
pause
