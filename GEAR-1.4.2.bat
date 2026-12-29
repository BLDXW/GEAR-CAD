@echo off
setlocal
set "GEAR_VERSION=1.4.2"
call "%~dp0GEAR10.bat" %*
exit /b %errorlevel%
