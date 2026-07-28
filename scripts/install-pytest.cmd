@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  echo Project virtual environment is missing: .venv
  pause
  exit /b 1
)

echo Installing the project and its test dependencies...
".venv\Scripts\python.exe" -m pip install --editable ".[dev]"
if errorlevel 1 (
  echo.
  echo pytest installation failed. Keep this window open and tell Codex.
  pause
  exit /b 1
)

echo.
".venv\Scripts\python.exe" -m pytest --version
echo.
echo pytest installation completed.
pause
