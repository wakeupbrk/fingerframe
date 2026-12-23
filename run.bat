@echo off
REM Launch FINGERFRAME on Windows, creating the virtualenv on first run.
REM Any arguments are passed through, e.g.  run.bat --theme 3 --shape lens
setlocal
cd /d "%~dp0"

set PY=.venv\Scripts\python.exe
REM Written only once every library is in.
set READY=.venv\.fingerframe-ready

if exist "%READY%" goto :launch
if not exist "%PY%" goto :install
"%PY%" -c "import cv2, mediapipe, numpy" >nul 2>&1 && goto :installed

:install
echo first run: creating .venv and installing dependencies
REM Whatever an interrupted install left behind.
if exist .venv rmdir /s /q .venv
where uv >nul 2>&1 || goto :install_pip
REM MediaPipe has no wheels for 3.13+ yet, so pin to 3.12.
uv venv --python 3.12 .venv || goto :failed
set VIRTUAL_ENV=.venv
uv pip install -r requirements.txt || goto :failed
goto :installed

:install_pip
py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :failed
"%PY%" -m pip install --quiet --upgrade pip
"%PY%" -m pip install -r requirements.txt || goto :failed

:installed
type nul > "%READY%"
echo.

:launch
"%PY%" fingerframe.py %*
exit /b %errorlevel%

:failed
echo.
echo Setup failed. You need Python 3.12 - MediaPipe has no wheels for 3.13+.
echo Get it from https://www.python.org/downloads/ or run: winget install Python.Python.3.12
exit /b 1
