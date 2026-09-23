@echo off
REM Wider SFT (paragraph answers). Writes checkpoints\wide_12L_768_sft_wide.
REM Seeds the chat SFT, not the facts run. Does not touch earlier checkpoint dirs.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-12L-768-sft-wide.ps1" %*
exit /b %ERRORLEVEL%
