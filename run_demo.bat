@echo off
REM Runs the forecaster end to end on synthetic demo data (no API key needed) and opens the dashboard.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (echo Run setup.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python forecaster.py demo || goto :err
python forecaster.py --root demo import-csv --dir demo/data/trends_csv || goto :err
python forecaster.py --root demo all || goto :err
start "" "demo\output\report.html"
echo Done. The dashboard has opened in your browser.
pause
exit /b 0
:err
echo Something failed above. Copy the error message and ask for help.
pause
exit /b 1
