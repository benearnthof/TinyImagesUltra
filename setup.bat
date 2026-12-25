
@echo off
setlocal

cd /d "%~dp0"

:: Configure uv to use the tiny environment
set "UV_PROJECT_ENVIRONMENT=tiny"

:: Check uv installation
where uv >nul 2>nul
if errorlevel 1 (
    echo ERROR: uv is not installed.
    echo Install with: winget install --id=astral-sh.uv -e
    pause
    exit /b 1
)

:: Initialize project if necessary
if not exist pyproject.toml (
    uv init --name tiny-images-ultra --python 3.12 --no-workspace
    if errorlevel 1 goto :error
)

:: Create virtual environment
if not exist tiny\Scripts\activate.bat (
    uv venv tiny --python 3.12
    if errorlevel 1 goto :error
)

:: Activate environment
call tiny\Scripts\activate.bat

:: Install dependencies
uv add torch torchvision numpy pillow matplotlib tqdm
if errorlevel 1 goto :error

:: Install development dependencies
uv add --dev pytest ruff
if errorlevel 1 goto :error

echo.
echo Setup completed successfully.
echo.
echo Environment: tiny
echo Activate with:
echo call tiny\Scripts\activate.bat
echo.
pause
exit /b 0

:error
echo.
echo ERROR: Project setup failed.
pause
exit /b 1


echo call .\tiny\Scripts\Activate.ps1