@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.12 .venv || goto fail
)
if not exist ".venv\ecos_ready" (
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto fail
    echo ok> .venv\ecos_ready
)
if /I "%~1"=="reproduce" (
    .venv\Scripts\python.exe -X utf8 experiment.py %2
) else if /I "%~1"=="scale" (
    .venv\Scripts\python.exe -X utf8 scaling.py
) else if /I "%~1"=="review" (
    .venv\Scripts\python.exe -X utf8 review.py
) else (
    .venv\Scripts\python.exe -X utf8 demo.py
)
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check the installation instructions in README.md.
pause
exit /b 1
