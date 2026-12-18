@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0..\runtime\.venv\Scripts\python.exe"
if not exist "%PY%" goto missing
if not exist "%~dp0craft091.py" goto missing
if "%~1"=="" (
 "%PY%" "%~dp0craft091.py" --self-test
) else (
 "%PY%" "%~dp0craft091.py" %*
)
if errorlevel 1 goto fail
echo Completed.
pause
exit /b 0
:missing
echo Check Python runtime and place craft091.py next to this launcher.
:fail
echo Not verified. Check the error above.
pause
exit /b 1

