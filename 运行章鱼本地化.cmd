@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "CANDIDATE_ID=7f2da9b2-71dc-51ea-91d2-334c2a1c9887"
set "LOG_DIR=%~dp0work\%CANDIDATE_ID%"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

echo The Insane Biology of: The Octopus
echo Candidate: %CANDIDATE_ID%
echo Unattended full production: preprocess, cover, description, localization,
echo quality gate, and Bilibili publishing when all hard gates pass.
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass ^
  -File "%~dp0scripts\run-candidate-localization.ps1" ^
  -CandidateId "%CANDIDATE_ID%"

if errorlevel 1 (
  echo.
  echo Localization stopped at a failed stage.
  echo Log: %LOG_DIR%\localization-run.log
) else (
  echo.
  echo Localization completed.
  echo Work directory: %LOG_DIR%\localization
)
echo.
pause
