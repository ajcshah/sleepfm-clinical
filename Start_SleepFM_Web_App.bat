@echo off
setlocal
title SleepFM-Clinical Local Web App
cd /d "%~dp0"
echo.
echo SleepFM-Clinical - Local PSG Analysis Web App
echo All processing runs locally on this computer. Keep this window open while using the app.
echo.
where py >nul 2>nul
if errorlevel 1 goto use_python
py -3 "%~dp0launcher_bootstrap.py" %*
goto finished
:use_python
where python >nul 2>nul
if errorlevel 1 goto no_python
python "%~dp0launcher_bootstrap.py" %*
goto finished
:no_python
echo Python 3.10+ (64-bit) was not found on PATH.
echo Install Python from https://www.python.org/downloads/ and double-click this file again.
goto pause_end
:finished
if not errorlevel 1 goto end
echo.
echo Startup failed. The specific error is shown above.
:pause_end
pause
:end
endlocal
