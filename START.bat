@echo off
cd /d "%~dp0"
if not exist runtime\.venv\Scripts\python.exe (
 py -3.12 -m venv runtime\.venv || goto fail
)
runtime\.venv\Scripts\python.exe -c "import cv2,cadquery,scipy,PIL,tkinter" || runtime\.venv\Scripts\python.exe -m pip install -r CORE\requirements.txt || goto fail
call CORE\LOCAL.bat
exit /b
:fail
echo Check Python 3.12 x64, Tk and network.
pause
exit /b 1
