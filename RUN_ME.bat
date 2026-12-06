@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
TITLE OmniRAG Studio - Instant Chrome Launcher
COLOR 0B

:: Locate Google Chrome on Windows
set "CHROME_EXE="
if exist "C:\Program Files\Google\Chrome\Application\chrome.exe" set "CHROME_EXE=C:\Program Files\Google\Chrome\Application\chrome.exe"
if exist "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe" set "CHROME_EXE=C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" set "CHROME_EXE=%LocalAppData%\Google\Chrome\Application\chrome.exe"

echo ========================================================
echo            OMNIRAG STUDIO - QUICK LAUNCHER
echo ========================================================
echo.

:: Check if .env exists and actually has saved keys (more than 60 bytes)
set "NEED_KEYS=1"
if exist ".env" for %%A in (".env") do if %%~zA GTR 60 set "NEED_KEYS=0"
if "!NEED_KEYS!"=="0" goto :SKIP_KEYS

echo [SETUP] Please configure your 3 API keys below.
echo.
echo Clickable Underlined API Key Links (Ctrl + Click in terminal):
powershell -NoProfile -Command "$e=[char]27; $b=[char]7; Write-Host ('  1. ' + $e + ']8;;https://aistudio.google.com/app/apikey' + $b + $e + '[4;96mGoogle AI Studio' + $e + '[0m' + $e + ']8;;' + $b + ' : ' + $e + '[4;96mhttps://aistudio.google.com/app/apikey' + $e + '[0m'); Write-Host ('  2. ' + $e + ']8;;https://console.groq.com/keys' + $b + $e + '[4;96mGroq Cloud      ' + $e + '[0m' + $e + ']8;;' + $b + ' : ' + $e + '[4;96mhttps://console.groq.com/keys' + $e + '[0m'); Write-Host ('  3. ' + $e + ']8;;https://dashboard.cohere.com/api-keys' + $b + $e + '[4;96mCohere AI       ' + $e + '[0m' + $e + ']8;;' + $b + ' : ' + $e + '[4;96mhttps://dashboard.cohere.com/api-keys' + $e + '[0m')"
echo.
set /p "OPEN_NOW=Type Y and press Enter to open all 3 websites in Google Chrome now (or press Enter to skip): "
if /I "!OPEN_NOW!"=="Y" goto :OPEN_KEY_SITES
goto :ENTER_KEYS

:OPEN_KEY_SITES
echo Opening Google AI Studio, Groq Cloud, and Cohere in Google Chrome...
if defined CHROME_EXE goto :CHROME_KEY_SITES
start "" "https://aistudio.google.com/app/apikey"
start "" "https://console.groq.com/keys"
start "" "https://dashboard.cohere.com/api-keys"
goto :ENTER_KEYS

:CHROME_KEY_SITES
start "" "!CHROME_EXE!" "https://aistudio.google.com/app/apikey" "https://console.groq.com/keys" "https://dashboard.cohere.com/api-keys"

:ENTER_KEYS
echo.
set /p "USER_GOOGLE=1. Paste your Google AI Studio API Key: "
set /p "USER_GROQ=2. Paste your Groq Cloud API Key: "
set /p "USER_COHERE=3. Paste your Cohere AI API Key: "

echo GOOGLE_API_KEY=!USER_GOOGLE!> ".env"
echo GROQ_API_KEY=!USER_GROQ!>> ".env"
echo COHERE_API_KEY=!USER_COHERE!>> ".env"
echo.
echo [SUCCESS] API keys saved to .env!

:SKIP_KEYS
echo [INFO] API keys verified in .env.
echo.

:: Bypass Streamlit first-time email prompt so it never freezes
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
echo [general]> "%USERPROFILE%\.streamlit\credentials.toml"
echo email = "">> "%USERPROFILE%\.streamlit\credentials.toml"

:: Only install packages on the very first run
if exist ".setup_complete" goto :FAST_BOOT
echo [1/2] First-time setup: Installing required Python packages...
python -m pip install python-dotenv streamlit llama-index chromadb groq pymupdf rapidocr-onnxruntime cohere pillow google-generativeai arize-phoenix openinference-instrumentation-llama-index llama-index-llms-groq llama-index-embeddings-gemini llama-index-vector-stores-chroma llama-index-postprocessor-cohere-rerank
echo done> ".setup_complete"
goto :LAUNCH_APP

:FAST_BOOT
echo [1/2] Fast Boot: Dependencies already installed.

:LAUNCH_APP
echo.
echo [2/2] Starting server and opening OmniRAG Studio in Google Chrome...
start "" /b python -c "import socket,time,subprocess,os,webbrowser; next((1 for _ in range(60) if socket.socket().connect_ex(('127.0.0.1',8501))==0 or time.sleep(0.4)),None); c=next((p for p in [r'C:\Program Files\Google\Chrome\Application\chrome.exe',r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',os.path.expandvars(r'%%LocalAppData%%\Google\Chrome\Application\chrome.exe')] if os.path.exists(p)),None); subprocess.Popen([c,'http://localhost:8501']) if c else webbrowser.open('http://localhost:8501')"
python -m streamlit run app.py --server.headless true --server.port 8501
pause
