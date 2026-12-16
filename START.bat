@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "P=.venv\Scripts\python.exe"
if exist "%P%" goto probe
if exist .venv goto repair
py -3.12 -m venv .venv || python -m venv .venv || goto fail
:probe
"%P%" -c "import sys; print(sys.version)" && goto deps
:repair
if not exist ".tools\bin\uv.exe" goto moved
for /d %%D in (".runtime\cpython-3.12.*-windows-x86_64-none") do (
 if exist "%%~fD\python.exe" (
  ".tools\bin\uv.exe" venv --allow-existing --python "%%~fD\python.exe" .venv || goto fail
  goto deps
 )
)
:moved
echo Broken environment. Rename .venv to an unused backup name and restart with Python 3.12 installed.
goto fail
:deps
"%P%" -c "import cv2,cadquery,scipy,numpy,PIL,tkinter; assert cadquery.__version__=='2.7.0'" && goto check
"%P%" -m pip install -r requirements.txt || goto fail
:check
"%P%" -c "import cv2,scipy,numpy,PIL,tkinter,cadquery as cq; print('CadQuery',cq.__version__); assert abs(cq.Workplane().box(2,3,4).val().Volume()-24)<1e-7" || goto fail
if /i "%~1"=="--check" exit /b 0
if not exist samples\plate\scene.json (
 "%P%" generate_samples.py || goto fail
)
"%P%" desktop.py || goto fail
exit /b 0
:fail
echo Check Python 3.12 x64, Tcl/Tk and network. See README.txt.
if /i not "%~1"=="--check" pause
exit /b 1
