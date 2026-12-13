@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py --browser.gatherUsageStats false
) else (
    streamlit run app.py --browser.gatherUsageStats false
)
