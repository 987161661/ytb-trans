@echo off
setlocal
title Audio Separator + BS-RoFormer
echo.
echo This repairs the isolated runtime with a pinned CUDA build.
echo Bootstrap wheels use direct TUNA curl/Windows TLS.
echo Overseas CUDA packages use the validated local proxy and uv certificate checks.
echo uv and the audio-separator wheel are checked against fixed SHA-256 hashes.
echo It then runs the 30-second instrumental_clean separation test.
echo No SAM Audio or Git source installation is used.
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-and-run-audio-separator.ps1"
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%EXIT_CODE%"=="0" (
  echo Audio Separator setup or inference stopped at a failed stage.
  echo Keep this window open and tell Codex.
) else (
  echo Audio Separator outputs are ready for listening.
  echo Return to Codex for quality validation.
)
echo.
pause
exit /b %EXIT_CODE%
