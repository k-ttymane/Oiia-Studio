@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto missing
"%PY%" -m oiia.preflight || goto missing
"%PY%" -m oiia
if errorlevel 1 (pause & exit /b 1)
exit /b 0
:missing
echo This folder's virtual environment is missing or incomplete. Run setup-windows.bat here first.
echo Do not copy a .venv from another directory; Python virtual environments are not portable.
pause
exit /b 1
