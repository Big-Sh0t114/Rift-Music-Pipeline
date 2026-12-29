@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || (
    echo [ERROR] Cannot access the Rift Music Pipeline directory.
    pause
    exit /b 1
)
where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Install uv and add it to PATH, then try again.
    popd
    pause
    exit /b 1
)
call scripts\proxy_env.bat
echo Checking Rift Music Pipeline. Press Ctrl+C to stop.
if not defined UV_CACHE_DIR (
    if defined MUSIC_RUNTIME_DATA_DIR (
        set "UV_CACHE_DIR=%MUSIC_RUNTIME_DATA_DIR%\cache\uv"
    ) else (
        set "UV_CACHE_DIR=%~dp0.runtime\cache\uv"
    )
)
uv run --no-project --python 3.11.14 --with-requirements requirements.txt python -B -u scripts/manage.py serve --interactive --prepare
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Rift Music Pipeline exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
