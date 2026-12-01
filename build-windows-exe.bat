@echo off
setlocal
cd /d "%~dp0"
rem Dedicated clean build environment. Never copy the legacy CUDA .venv.
if not exist ".venv-core\Scripts\python.exe" (
    py -3.11 -m venv .venv-core || goto failed
)
set "PY=.venv-core\Scripts\python.exe"
"%PY%" packaging\check_source.py || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" packaging\build_portable.py || goto failed
echo Launch dist\OIIA Studio\OIIA-Studio.exe
pause
exit /b 0
:failed
echo Build failed. Check error above; Python 3.11 x64 and FFmpeg required.
pause
exit /b 1
