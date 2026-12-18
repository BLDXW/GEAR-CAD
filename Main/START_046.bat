@echo off
cd /d "%~dp0"
"..\runtime\.venv\Scripts\python.exe" desktop.py
if errorlevel 1 pause
