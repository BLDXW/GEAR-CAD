@echo off
setlocal
cd /d "%~dp0"
set "PY=runtime\.venv\Scripts\python.exe"
if not exist "%PY%" (
 py -3.12 -m venv runtime\.venv || goto fail
)
"%PY%" -c "import tkinter,cv2,scipy,numpy,cadquery,PIL" || "%PY%" -m pip install -r Main\requirements.txt || goto fail
call Main\START.bat %*
exit /b %errorlevel%
:fail
echo Check Python 3.12 x64, Tk and network.
if "%~1"=="" pause
exit /b 1
