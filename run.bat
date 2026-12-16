@echo off
setlocal EnableExtensions
title ApplyForge Full Stack (Strata + GUI + Main)
cd /d "%~dp0"

set "PYTHON_EXE="
if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" set "PYTHON_EXE=%CONDA_PREFIX%\python.exe"
)
if not defined PYTHON_EXE (
    if exist "%LOCALAPPDATA%\miniconda3\envs\py3120\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\miniconda3\envs\py3120\python.exe"
)
if not defined PYTHON_EXE (
    if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
)
if not defined PYTHON_EXE (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PYTHON_EXE set "PYTHON_EXE=%%I"
    )
)

if not defined PYTHON_EXE (
    echo [ERROR] Could not locate Python executable (expected py3120 or .venv^).
    pause
    exit /b 1
)

echo Launching ApplyForge (Strata + GUI + Main^) using: %PYTHON_EXE%
echo Closing this window [X] or pressing Ctrl+C stops all launched processes.
echo.

"%PYTHON_EXE%" "%~dp0scripts\launch_stack.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ApplyForge] Exited with code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
