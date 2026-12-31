@echo off
setlocal
set "GEAR_VERSION=ECHO"
call "%~dp0GEAR10.bat" %*
exit /b %errorlevel%
