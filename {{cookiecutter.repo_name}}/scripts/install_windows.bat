@echo off
echo Installing the Pixi environment with the Windows Harmony build toolchain...
call "%~dp0pixi_windows.bat" install
if errorlevel 1 exit /b %errorlevel%

call "%~dp0pixi_windows.bat" run python -c "import harmonypy, inmoose; print('harmonypy', harmonypy.__version__); print('inmoose imported')"
exit /b %errorlevel%
