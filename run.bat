@echo off
REM Start the Voice Data Analyst (Windows). Run setup first: see README.
call .venv\Scripts\activate.bat
python -m analyst.server
