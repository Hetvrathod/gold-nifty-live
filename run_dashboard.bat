@echo off
cd /d "%~dp0"
echo Starting the Gold-Nifty dashboard. It opens in your browser; close this window to stop it.
python -m streamlit run app.py
pause
