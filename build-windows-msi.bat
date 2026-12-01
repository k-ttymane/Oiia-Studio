@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-core\Scripts\python.exe" (
  echo Run build-windows-exe.bat first.
  pause
  exit /b 1
)
".venv-core\Scripts\python.exe" packaging\build_msi.py
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
