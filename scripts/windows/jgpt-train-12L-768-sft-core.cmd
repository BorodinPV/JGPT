@echo off
REM Repeated-probe SFT after 12L facts. Writes checkpoints\wide_12L_768_sft_core.
REM Does not touch checkpoints\wide_12L_768_sft or checkpoints\wide_12L_768_sft_facts.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-12L-768-sft-core.ps1" %*
exit /b %ERRORLEVEL%
