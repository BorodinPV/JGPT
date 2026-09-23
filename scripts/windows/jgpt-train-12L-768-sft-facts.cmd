@echo off
REM Factual SFT after 12L chat SFT. Writes checkpoints\wide_12L_768_sft_facts.
REM Does not touch checkpoints\wide_12L_768_sft or the pretrain dir.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-12L-768-sft-facts.ps1" %*
exit /b %ERRORLEVEL%
