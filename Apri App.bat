@echo off
cd /d "%~dp0"

:: Avvia il server in una finestra separata minimizzata
start /min "KB AI Server" venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000

:: Aspetta che il server sia pronto
timeout /t 3 /nobreak >nul

:: Apri il browser
start http://localhost:8000
