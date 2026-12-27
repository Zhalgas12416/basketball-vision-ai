@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%;%CD%\.venv\Lib\site-packages;%CD%\..\basketball-vision-ai\.venv\Lib\site-packages"
set "PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=%CD%\.venv\Scripts\python.exe"
set "PYTHONDONTWRITEBYTECODE=1"
set "CUDA_VISIBLE_DEVICES=-1"
"%PY%" -m evaluation.blind_studio %*
if errorlevel 1 (
  if "%~1"=="" pause
  exit /b 1
)
