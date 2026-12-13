@echo off
cd /d "%~dp0"
echo ============================================================
echo   Running Project 3: HR Analytics Dashboard...
echo ============================================================
python "%~dp0hr_analytics_dashboard.py"
start "" "%~dp0hr_dashboard.html"
echo Done! Opening hr_dashboard.html...
