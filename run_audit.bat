@echo off
REM Audits every URL in competitors.txt (no API key needed) and opens the comparison.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (echo Run setup.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python page_optimizer.py --urls competitors.txt --keyword "diwali sale" --no-llm
if exist audit_output\comparison.csv start "" "audit_output\comparison.csv"
pause
