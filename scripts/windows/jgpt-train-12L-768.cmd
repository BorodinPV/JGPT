@echo off
REM 12L d=768 books pretrain ~139M (does not touch wide_28L_*, sft_37L_*, wide_20L_*).
REM Stop: .\scripts\windows\jgpt-stop-train.cmd  (Ctrl+C here asks "terminate batch" and kills java)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0jgpt-train-12L-768.ps1" %*
exit /b %ERRORLEVEL%
