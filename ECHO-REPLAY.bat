@echo off
setlocal
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "GEAR_PY=%~dp0runtime\.venv\Scripts\python.exe"
if not exist "%GEAR_PY%" set "GEAR_PY=%~dp0..\GEAR-CAD\runtime\.venv\Scripts\python.exe"
if not exist "%GEAR_PY%" set "GEAR_PY=python"
"%GEAR_PY%" -X utf8 -u "%~dp0research\echo\replay.py"
exit /b %errorlevel%
