@echo off
echo ========================================
echo Starting OmniRAG Studio...
echo ========================================
python -m pip install -r requirements.txt
streamlit run app.py
pause
