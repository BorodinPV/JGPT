@echo off
REM Mixed clean+facts SFT. Writes checkpoints\wide_28L_sft_mix.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-28L-wide-sft-mix.ps1" %*
exit /b %ERRORLEVEL%
