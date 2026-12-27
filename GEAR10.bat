@echo off
"%~dp0runtime\.venv\Scripts\python.exe" -X utf8 -u "%~dp0Main\gear10.py" %*
exit /b %errorlevel%
