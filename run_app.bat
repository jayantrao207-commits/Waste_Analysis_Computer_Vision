@echo off
cd /d "%~dp0"
"%~dp0Waste_Analysis_Computer_Vision-main\venv\Scripts\python.exe" -m streamlit run "%~dp0Waste_Analysis_Computer_Vision-main\app.py"
pause
