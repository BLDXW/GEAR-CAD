@echo off
setlocal
set "GEAR_VERSION=1.6.0"
call "%~dp0GEAR10.bat" %*
exit /b %errorlevel%
