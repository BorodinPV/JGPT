@echo off
REM Short factual SFT after 28L-wide chat SFT. Writes checkpoints\wide_28L_sft_facts.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-28L-wide-sft-facts.ps1" %*
exit /b %ERRORLEVEL%
