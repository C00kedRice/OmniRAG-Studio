@echo off
TITLE OmniRAG Studio Setup & Launcher
COLOR 0B
echo ========================================================
echo        WELCOME TO OMNIRAG STUDIO LAUNCHER
echo ========================================================
echo.

:: Check if .env already exists. If not, prompt the user for API keys interactively.
if exist .env (
    echo [INFO] Found existing .env configuration file. Skipping key setup.
) else (
    echo [SETUP] No .env file found. Let's configure your API keys.
    echo Please paste your API keys when prompted below.
    echo.
    
    set /p "USER_GOOGLE=Enter your Google Gemini API Key: "
    set /p "USER_GROQ=Enter your Groq API Key: "
    set /p "USER_COHERE=Enter your Cohere API Key: "
    
    :: Write the keys into a new local .env file automatically
    echo GOOGLE_API_KEY=%USER_GOOGLE% > .env
    echo GROQ_API_KEY=%USER_GROQ% >> .env
    echo COHERE_API_KEY=%USER_COHERE% >> .env
    
    echo.
    echo [SUCCESS] .env configuration created successfully!
)

echo.
echo ========================================================
echo [1/2] Installing required Python dependencies...
echo ========================================================
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo.
echo ========================================================
echo [2/2] Launching OmniRAG Studio Web Interface...
echo ========================================================
streamlit run app.py

pause
