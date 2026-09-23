@echo off
REM 12L-768 SFT. New dir checkpoints\wide_12L_768_sft. Does not touch the pretrain dir or wide_28L_sft.
REM Stop the pretrain first: .\scripts\windows\jgpt-stop-train.cmd
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-12L-768-sft.ps1" %*
exit /b %ERRORLEVEL%
