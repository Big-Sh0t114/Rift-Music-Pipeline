@echo off
rem Runs inside the launcher's SETLOCAL, before uv resolves any dependencies.
if not defined HTTP_PROXY if defined ALL_PROXY set "HTTP_PROXY=%ALL_PROXY%"
if not defined HTTPS_PROXY if defined ALL_PROXY set "HTTPS_PROXY=%ALL_PROXY%"
if not defined HTTP_PROXY if not defined HTTPS_PROXY exit /b 0
if "%NO_PROXY%"=="*" exit /b 0
if defined NO_PROXY (
    set "NO_PROXY=%NO_PROXY%,localhost,127.0.0.1,::1,[::1]"
) else (
    set "NO_PROXY=localhost,127.0.0.1,::1,[::1]"
)
exit /b 0
