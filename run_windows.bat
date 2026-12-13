@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "VENV=.venv"
if not exist ".venv\Scripts\python.exe" if exist "venv.local.txt" set /p "VENV="<"venv.local.txt"
setlocal EnableDelayedExpansion
if not exist "!VENV!\Scripts\python.exe" (
    echo Python environment missing. Run setup.ps1 first. See README.md.
    pause
    popd
    exit /b 1
)
echo Starting TRELLIS.2 in private mode. Press Ctrl+C to stop.
"!VENV!\Scripts\python.exe" -I -S -B launcher_env.py
set "RC=!errorlevel!"
if not "!RC!"=="0" pause
popd
exit /b !RC!
