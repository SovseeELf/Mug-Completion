@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "HOST=127.0.0.1"
set "REQ_PORT=5001"
if not "%~1"=="" set "REQ_PORT=%~1"
if not "%~2"=="" set "HOST=%~2"

set "DEP_CHECK=import sys,importlib.util as u; sys.exit(0 if all(u.find_spec(m) for m in ('torch','torchaudio','transformers','flask','peft','hydra','yaml','nnAudio','einops','pydub','av','slider','rosu_pp_py','psutil')) else 1)"

rem --- 1. Fast check for a ready Python environment (.venv first, then Conda/PATH) ---
set "PY="
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -c "%DEP_CHECK%" >nul 2>nul
    if not errorlevel 1 set "PY=%~dp0.venv\Scripts\python.exe"
)
if not defined PY if defined PYTHON_EXE if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" -c "%DEP_CHECK%" >nul 2>nul
    if not errorlevel 1 set "PY=%PYTHON_EXE%"
)
if not defined PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    "%CONDA_PREFIX%\python.exe" -c "%DEP_CHECK%" >nul 2>nul
    if not errorlevel 1 set "PY=%CONDA_PREFIX%\python.exe"
)
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" (
    "%USERPROFILE%\miniconda3\python.exe" -c "%DEP_CHECK%" >nul 2>nul
    if not errorlevel 1 set "PY=%USERPROFILE%\miniconda3\python.exe"
)
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" -c "%DEP_CHECK%" >nul 2>nul
    if not errorlevel 1 set "PY=%USERPROFILE%\anaconda3\python.exe"
)
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "%DEP_CHECK%" >nul 2>nul
        if not errorlevel 1 set "PY=python"
    )
)

rem --- 2. Auto-install missing dependencies into .venv via install.bat ---
if not defined PY (
    echo [INFO] Required dependencies are not installed yet.
    echo [INFO] Running install.bat to set up .venv and dependencies...
    echo.
    if not exist "%~dp0install.bat" (
        echo [ERROR] install.bat not found.
        pause
        exit /b 1
    )
    call "%~dp0install.bat" --no-pause
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
    if exist "%~dp0.venv\Scripts\python.exe" (
        set "PY=%~dp0.venv\Scripts\python.exe"
    ) else (
        echo [ERROR] Virtual environment was not created.
        pause
        exit /b 1
    )
)

rem --- 3. Verify or download official Mapperatorinator-v32 base model ---
set "BASE_MODEL=%~dp0models\mapperatorinator-v32\74f22583400d259bf424819e11027c17933efe54\gamemode=3\model.safetensors"
set "DEFAULT_CKPT=%~dp0preserved_checkpoints\v1"

if not exist "%BASE_MODEL%" (
    if exist "%DEFAULT_CKPT%\p6_manifest.json" (
        echo [INFO] Official Mapperatorinator-v32 base model not found.
        echo [INFO] Downloading base model from Hugging Face...
        "%PY%" "%~dp0restore_p6_base.py" --checkpoint "%DEFAULT_CKPT%"
        if errorlevel 1 (
            echo.
            echo [ERROR] Failed to download base model. Check your network/proxy and retry.
            pause
            exit /b 1
        )
        echo [INFO] Base model verified and ready.
        echo.
    ) else (
        echo [WARN] Base model not found at:
        echo        %BASE_MODEL%
        echo.
    )
)

rem --- 4. Launch Studio directly (auto +1 port & auto-open browser as soon as ready) ---
echo ========================================================
echo  Mapperatorinator 4K Studio
echo  Python : %PY%
echo ========================================================
echo.
echo [INFO] Starting Studio server... Press Ctrl+C to stop.
echo.

"%PY%" "%~dp0fill_webui.py" --host "%HOST%" --port "%REQ_PORT%" --open-browser
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo [INFO] Server exited with code %EXIT_CODE%.
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
