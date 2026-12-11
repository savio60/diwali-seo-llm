@echo off
REM One-time setup: creates the virtual environment and installs packages.
cd /d "%~dp0"
echo Creating virtual environment...
python -m venv .venv || (echo Python not found. Install Python 3.12 and tick "Add python.exe to PATH". & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing packages (5-15 minutes the first time)...
pip install -r requirements.txt || (echo Install failed. Check your internet connection and Python version. & pause & exit /b 1)
echo.
echo Setup complete. Next: double-click run_demo.bat
pause
