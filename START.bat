@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 py -3.12 -m venv .venv || python -m venv .venv || goto fail
)
.venv\Scripts\python.exe -c "import cv2,cadquery,scipy,PIL,tkinter" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
if not exist samples\plate\scene.json .venv\Scripts\python.exe generate_samples.py || goto fail
.venv\Scripts\python.exe desktop.py || goto fail
exit /b
:fail
echo Check Python 3.12 x64, Tcl/Tk and network. See README.txt.
pause
