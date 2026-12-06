@echo off
cd /d "%~dp0"
TITLE OmniRAG Studio - Instant Launcher
COLOR 0B
echo ========================================================
echo            OMNIRAG STUDIO - QUICK LAUNCHER
echo ========================================================
echo.

:: 1. First-time API Key Setup with Direct Browser Links
if not exist ".env" (
    echo [SETUP] No API keys found yet!
    echo.
    echo Direct links to create your FREE API keys in 30 seconds:
    echo   1. Google Gemini : https://aistudio.google.com/app/apikey
    echo   2. Groq Cloud    : https://console.groq.com/keys
    echo   3. Cohere AI     : https://dashboard.cohere.com/api-keys
    echo.
    set /p "OPEN_LINKS=Would you like to open these 3 websites in your browser right now? (Y/N): "
    if /I "%OPEN_LINKS%"=="Y" (
        start https://aistudio.google.com/app/apikey
        start https://console.groq.com/keys
        start https://dashboard.cohere.com/api-keys
    )
    echo.
    set /p "USER_GOOGLE=1. Paste your Google Gemini API Key: "
    set /p "USER_GROQ=2. Paste your Groq API Key: "
    set /p "USER_COHERE=3. Paste your Cohere API Key: "

    :: No spaces before > so keys stay 100% clean
    (
        echo GOOGLE_API_KEY=%USER_GOOGLE%
        echo GROQ_API_KEY=%USER_GROQ%
        echo COHERE_API_KEY=%USER_COHERE%
    ) > ".env"
    echo.
    echo [SUCCESS] Keys saved to .env!
)

:: 2. Fast Launch: Only install packages the VERY FIRST time
if not exist ".setup_complete" (
    echo [FIRST RUN] Installing required packages (this only happens once)...
    python -m pip install python-dotenv streamlit llama-index chromadb groq pymupdf rapidocr-onnxruntime cohere pillow arize-phoenix openinference-instrumentation-llama-index llama-index-llms-groq llama-index-embeddings-gemini llama-index-vector-stores-chroma llama-index-postprocessor-cohere-rerank
    echo done > ".setup_complete"
) else (
    echo [FAST BOOT] Dependencies already installed. Launching instantly...
)

echo.
echo Opening OmniRAG Studio in your browser...
streamlit run app.py
pause
