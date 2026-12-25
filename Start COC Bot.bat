@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    start "" pyw home.py
) else (
    start "" "%LOCALAPPDATA%\Programs\Python\Python313\pythonw.exe" home.py
)
