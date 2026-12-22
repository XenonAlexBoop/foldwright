@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
if not exist ".venv\ready" (
  echo Setting up Foldwright. This happens once and takes a few minutes...
  %PY% -m venv .venv || goto :nopython
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
  echo ok> ".venv\ready"
)
".venv\Scripts\python.exe" run.py
if errorlevel 1 pause
exit /b
:nopython
echo Python was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
exit /b 1
:failed
echo The download failed. Check your internet connection and try again.
pause
exit /b 1
