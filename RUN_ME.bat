@echo off
cd /d "%~dp0"
TITLE OmniRAG Studio - Instant Launcher
COLOR 0B
echo ========================================================
echo            OMNIRAG STUDIO - QUICK LAUNCHER
echo ========================================================
echo.

:: 1. First-Time API Key Setup with Direct Browser Links
if not exist ".env" (
    echo [SETUP] No .env file found. Let's set up your free API keys!
    echo.
    echo Direct links to create your FREE API keys in 30 seconds:
    echo   1. Google Gemini : https://aistudio.google.com/app/apikey
    echo   2. Groq Cloud    : https://console.groq.com/keys
    echo   3. Cohere AI     : https://dashboard.cohere.com/api-keys
    echo.
    set /p "OPEN_LINKS=Open these 3 websites in your browser right now? (Y/N): "
    if /I "%OPEN_LINKS%"=="Y" (
        start https://aistudio.google.com/app/apikey
        start https://console.groq.com/keys
        start https://dashboard.cohere.com/api-keys
    )
    echo.
    set /p "USER_GOOGLE=1. Paste your Google Gemini API Key: "
    set /p "USER_GROQ=2. Paste your Groq API Key: "
    set /p "USER_COHERE=3. Paste your Cohere API Key: "

    (
        echo GOOGLE_API_KEY=%USER_GOOGLE%
        echo GROQ_API_KEY=%USER_GROQ%
        echo COHERE_API_KEY=%USER_COHERE%
    ) > ".env"
    echo.
    echo [SUCCESS] API keys saved cleanly to .env!
)

:: 2. Fast Launch: Only install dependencies on the very first run
if not exist ".setup_complete" (
    echo [FIRST RUN] Installing required Python packages (only happens once)...
    python -m pip install python-dotenv streamlit llama-index chromadb groq pymupdf rapidocr-onnxruntime cohere pillow google-generativeai arize-phoenix openinference-instrumentation-llama-index llama-index-llms-groq llama-index-embeddings-gemini llama-index-vector-stores-chroma llama-index-postprocessor-cohere-rerank
    echo done > ".setup_complete"
) else (
    echo [FAST BOOT] Dependencies already installed. Launching instantly...
)

echo.
echo Opening OmniRAG Studio in your browser...
streamlit run app.py
pause
