@echo off
rem Build standalone Windows executable with the Darkframe icon embedded by default.
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Creating Python virtual environment in .venv ...
    python -m venv .venv || goto :err
    "%PY%" -m pip install --upgrade pip || goto :err
    "%PY%" -m pip install -r requirements.txt || goto :err
)

"%PY%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller ...
    "%PY%" -m pip install "pyinstaller==6.22.3" || goto :err
)

echo Building dist\Darkframe\Darkframe.exe with Darkframe icon ...
set "HEIF_ARG="
"%PY%" -c "import pillow_heif" >nul 2>&1 && set "HEIF_ARG=--collect-all pillow_heif"
if not exist "Darkframe.spec" (
    echo ERROR: Darkframe.spec is missing; it is tracked in git and required for reproducible builds.
    goto :err
)
"%PY%" -m PyInstaller --noconfirm --clean "Darkframe.spec" || goto :err
copy /Y "LICENSE" "dist\Darkframe\LICENSE" >nul
if exist "THIRD_PARTY_NOTICES.md" copy /Y "THIRD_PARTY_NOTICES.md" "dist\Darkframe\THIRD_PARTY_NOTICES.md" >nul

rem Refresh Windows Explorer icon cache so the Darkframe exe icon appears immediately
"%PY%" -c "import ctypes; ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)" >nul 2>&1

echo.
echo Build complete: dist\Darkframe\Darkframe.exe
exit /b 0

:err
echo Build failed.
exit /b 1
