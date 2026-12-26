@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\.venv\Lib\site-packages;%CD%"
set "PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=%CD%\.venv\Scripts\python.exe"
if /i "%~1"=="--check" (
  "%PY%" -c "from evaluation.annotation_studio import *; t=tk.Tk(); t.withdraw(); s=Studio(t); t.update(); s.close(); print('Studio ready')"
  exit /b
)
"%PY%" -m evaluation.annotation_studio
if errorlevel 1 pause
