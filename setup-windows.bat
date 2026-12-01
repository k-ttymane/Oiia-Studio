@echo off
setlocal
cd /d "%~dp0"
where ffmpeg >nul 2>&1 || (echo Install FFmpeg with winget install -e --id Gyan.FFmpeg then reopen this script. & goto failed)
where ffplay >nul 2>&1 || (echo FFplay is missing. Install a complete FFmpeg build. & goto failed)
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys,struct; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8, 'Use Python 3.11 x64'" || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -m oiia.preflight || goto failed
if /i "%~1"=="/cuda" ("%PY%" -m oiia runtime install cuda || goto failed)
echo Core setup complete. Choose optional AI runtime inside the GUI.
pause
exit /b 0
:failed
echo Setup failed. See error above.
pause
exit /b 1
