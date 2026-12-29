@echo off
setlocal
set "GEAR_PY=%~dp0runtime\.venv\Scripts\python.exe"
if not exist "%GEAR_PY%" set "GEAR_PY=%~dp0..\GEAR-CAD\runtime\.venv\Scripts\python.exe"
if not exist "%GEAR_PY%" set "GEAR_PY=python"
"%GEAR_PY%" -X utf8 -u "%~dp0Main\gear10.py" %*
exit /b %errorlevel%
