@echo off
setlocal
where.exe py.exe >nul 2>&1
if errorlevel 1 goto python
py.exe -3.13 -I -S -B -u -X utf8 "%~dp0windows\launch.py" %*
exit /b %errorlevel%
:python
python.exe -I -S -B -u -X utf8 "%~dp0windows\launch.py" %*
exit /b %errorlevel%
