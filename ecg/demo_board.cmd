@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -u demo_board.py %*
) else if exist "C:\Python314\python.exe" (
  "C:\Python314\python.exe" -u demo_board.py %*
) else (
  py -3.14 -u demo_board.py %*
)
set "demo_result=%errorlevel%"
echo.
echo Demo finished with exit code %demo_result%. See REPORT or FAILED above.
pause
exit /b %demo_result%
