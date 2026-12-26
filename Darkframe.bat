@echo off
rem Launch Darkframe from a source checkout (uses the local .venv).
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m darkframe.app %*
) else (
    echo Virtual environment not found. Create it with:
    echo   uv venv --python 3.11 .venv
    echo   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
)
