@echo off
REM Opens the Comment Perception Monitor dashboard in your browser. Run setup.bat once before this.
setlocal
cd /d "%~dp0"

if exist "E:\envs\cpm\python.exe" (
    set "PY=E:\envs\cpm\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY=%CD%\.venv\Scripts\python.exe"
) else (
    echo [!] No Python environment found. Double-click setup.bat first.
    pause
    exit /b 1
)
if exist E:\ set "HF_HOME=E:\hf-cache"

if not exist "models\toxicity-en\config.json" echo [!] DistilBERT v2 not found in models\toxicity-en - the app will use the public Detoxify model. Run setup.bat to add it.
if not exist .env echo [!] No .env file - the app will ask for your YouTube API key.

echo Starting the app. It opens in your browser; close this window to stop it.
"%PY%" -m streamlit run app\app.py --browser.gatherUsageStats false
if errorlevel 1 pause
