@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0..\runtime\.venv\Scripts\python.exe"
if not exist "%PY%" (
 echo Python runtime missing.
 exit /b 1
)
"%PY%" -X utf8 -u "%~dp0gear10.py" %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%
