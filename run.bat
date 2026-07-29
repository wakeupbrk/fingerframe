@echo off
REM Launch FINGERFRAME on Windows, creating the virtualenv on first run.
REM Any arguments are passed through, e.g.  run.bat --theme 3 --shape lens
setlocal
cd /d "%~dp0"

set PY=.venv\Scripts\python.exe

if not exist "%PY%" (
    echo first run: creating .venv and installing dependencies
    where uv >nul 2>&1
    if %errorlevel%==0 (
        REM MediaPipe has no wheels for 3.13+ yet, so pin to 3.12.
        uv venv --python 3.12 .venv || goto :failed
        set VIRTUAL_ENV=.venv
        uv pip install -r requirements.txt || goto :failed
    ) else (
        py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :failed
        "%PY%" -m pip install --quiet --upgrade pip
        "%PY%" -m pip install -r requirements.txt || goto :failed
    )
    echo.
)

"%PY%" fingerframe.py %*
exit /b %errorlevel%

:failed
echo.
echo Setup failed. You need Python 3.12 - MediaPipe has no wheels for 3.13+.
echo Get it from https://www.python.org/downloads/ or run: winget install Python.Python.3.12
exit /b 1
