@echo off
setlocal

cd /d "%~dp0"

:: Configure the virtual environment location
set "UV_PROJECT_ENVIRONMENT=%~dp0tiny"

:: Check whether uv is installed
where uv >nul 2>nul
if errorlevel 1 (
    echo ERROR: uv is not installed or not on PATH.
    pause
    exit /b 1
)

:: Synchronize dependencies
echo Synchronizing dependencies...
uv sync

if errorlevel 1 (
    echo.
    echo ERROR: Project setup failed.
    pause
    exit /b 1
)

endlocal
pause