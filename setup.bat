@echo off
REM One-time setup for the Comment Perception Monitor. Run it again any time; finished steps are skipped.
setlocal
cd /d "%~dp0"
echo.
echo ===== Comment Perception Monitor: setup =====
echo.

REM ---- 1. Python environment ---------------------------------------------
if exist "E:\envs\cpm\python.exe" (
    set "PY=E:\envs\cpm\python.exe"
    goto have_env
)
if exist ".venv\Scripts\python.exe" (
    set "PY=%CD%\.venv\Scripts\python.exe"
    goto have_env
)
echo [1/5] Creating a Python environment in .venv ...
py -3.11 -m venv .venv 2>nul || py -3 -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo [!] Could not create the environment. Install Python 3.11 from python.org and run setup.bat again.
    goto end
)
set "PY=%CD%\.venv\Scripts\python.exe"
:have_env
echo [1/5] Python: %PY%

REM Keep the large model downloads off the C: drive when E: exists
if exist E:\ set "HF_HOME=E:\hf-cache"

REM ---- 2. PyTorch with GPU support -----------------------------------------
"%PY%" -c "import torch" 2>nul
if errorlevel 1 (
    echo [2/5] Installing PyTorch with GPU support - this is a big download ...
    "%PY%" -m pip install --upgrade pip
    "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu121
) else (
    echo [2/5] PyTorch already installed
)

REM ---- 3. Other packages -----------------------------------------------------
echo [3/5] Installing the other packages ...
"%PY%" -m pip install -q -r requirements.txt
if errorlevel 1 (
    echo [!] Package installation failed. Check your internet connection and run setup.bat again.
    goto end
)

REM Stop Streamlit from asking for an e-mail address on first start
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" 2>nul
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

REM ---- 4. YouTube API key ----------------------------------------------------
findstr /r /c:"^YOUTUBE_API_KEY=..*" .env >nul 2>&1
if errorlevel 1 (
    if not exist .env copy .env.example .env >nul
    echo [4/5] Paste your YouTube API key after YOUTUBE_API_KEY= in Notepad, save, and close it.
    notepad .env
) else (
    echo [4/5] YouTube API key found in .env
)

REM ---- 5. Our model ---------------------------------------------------------
if exist "models\toxicity-en\config.json" goto check_model
echo.
echo [5/5] DistilBERT v2 is not in models\toxicity-en yet.
echo       Download the folder MyDrive\comment-monitor\v2\distilbert-v2 from Google Drive,
echo       then drag that folder into this window and press Enter.
echo       Press Enter without a folder to skip - the app then uses the public Detoxify model.
set "SRC="
set /p "SRC=Folder: "
if not defined SRC goto skip_model
set "SRC=%SRC:"=%"
if not exist "%SRC%\config.json" (
    echo [!] No config.json in "%SRC%". Run setup.bat again and drag the distilbert-v2 folder itself.
    goto end
)
xcopy "%SRC%" "models\toxicity-en\" /E /I /Y /Q >nul
:check_model
echo [5/5] Checking the model ...
"%PY%" tools\prepare_model.py
goto done
:skip_model
echo [5/5] Skipped. Run setup.bat again later to add the model.

:done
echo.
echo ===== Setup finished. Double-click start_app.bat to open the app. =====
:end
echo.
pause
