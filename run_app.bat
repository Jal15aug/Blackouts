@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo Virtual environment not found. Create it with:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)
echo Starting Odisha Rooftop Solar Adoption Platform...
echo Open http://localhost:8501 in your browser (press Ctrl+C to stop).
".venv\Scripts\streamlit.exe" run app.py
