@echo off
setlocal EnableExtensions

cd /d "%~dp0"

echo ========================================================
echo  Mapperatorinator 4K Studio - Dependency Installer
echo ========================================================
echo.

rem --- 1. Locate a base Python interpreter (>= 3.10) ---
set "BASE_PY="
if defined PYTHON_EXE (
    if exist "%PYTHON_EXE%" set "BASE_PY=%PYTHON_EXE%"
)
if not defined BASE_PY (
    where python >nul 2>nul
    if not errorlevel 1 set "BASE_PY=python"
)
if not defined BASE_PY if exist "%USERPROFILE%\miniconda3\python.exe" set "BASE_PY=%USERPROFILE%\miniconda3\python.exe"
if not defined BASE_PY if exist "%USERPROFILE%\anaconda3\python.exe" set "BASE_PY=%USERPROFILE%\anaconda3\python.exe"

if not defined BASE_PY (
    echo [ERROR] Python 3.10+ was not found.
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    echo Make sure to check "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

"%BASE_PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer is required.
    "%BASE_PY%" --version
    echo.
    pause
    exit /b 1
)

for /f "usebackq delims=" %%V in (`""%BASE_PY%" --version"`) do set "PY_VER=%%V"
echo [INFO] Base Python : %BASE_PY% (%PY_VER%)

rem --- 2. Check git (required to install slider from GitHub) ---
where git >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Git was not found in PATH.
    echo Please install Git from https://git-scm.com/downloads and retry.
    echo.
    pause
    exit /b 1
)

rem --- 3. Create project-local virtual environment (.venv) ---
set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [INFO] Creating local virtual environment in .venv ...
    "%BASE_PY%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [INFO] Reusing existing virtual environment in .venv
)

echo [INFO] Upgrading pip ...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip.
    pause
    exit /b 1
)

rem --- 4. Select PyTorch backend (auto-detect NVIDIA GPU, or pass cu128/cu126/cu124/cpu) ---
set "NO_PAUSE=0"
set "TORCH_VARIANT="
for %%A in (%*) do (
    if /i "%%~A"=="--no-pause" (
        set "NO_PAUSE=1"
    ) else (
        if not defined TORCH_VARIANT set "TORCH_VARIANT=%%~A"
    )
)
if not defined TORCH_VARIANT (
    where nvidia-smi >nul 2>nul
    if not errorlevel 1 (
        nvidia-smi >nul 2>nul
        if not errorlevel 1 (
            set "TORCH_VARIANT=cu128"
        ) else (
            set "TORCH_VARIANT=cpu"
        )
    ) else (
        set "TORCH_VARIANT=cpu"
    )
)

echo.
echo [INFO] Installing PyTorch (%TORCH_VARIANT%) ...
if /i "%TORCH_VARIANT%"=="cpu" (
    "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
) else (
    "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/%TORCH_VARIANT%
)
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install PyTorch (%TORCH_VARIANT%).
    echo Tip: For older NVIDIA drivers, try running: install.bat cu124
    echo      For CPU-only mode, try running:       install.bat cpu
    pause
    exit /b 1
)

rem --- 5. Install Studio & inference dependencies ---
echo.
echo [INFO] Installing Studio dependencies from requirements.txt ...
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

rem --- 6. Download & verify pinned official Mapperatorinator-v32 base model ---
set "BASE_MODEL=%~dp0models\mapperatorinator-v32\74f22583400d259bf424819e11027c17933efe54\gamemode=3\model.safetensors"
set "DEFAULT_CKPT=%~dp0preserved_checkpoints\v1"

if not exist "%BASE_MODEL%" (
    if exist "%DEFAULT_CKPT%\p6_manifest.json" (
        echo.
        echo [INFO] Downloading official Mapperatorinator-v32 base model (~830 MB)...
        "%VENV_PY%" "%~dp0restore_p6_base.py" --checkpoint "%DEFAULT_CKPT%"
        if errorlevel 1 (
            echo.
            echo [WARN] Base model download failed. You can retry later or run start_studio.bat.
        )
    )
) else (
    echo.
    echo [INFO] Official Mapperatorinator-v32 base model already present.
)

echo.
echo ========================================================
echo  Installation complete!
echo  Virtual environment : %VENV_DIR%
echo  Next step           : Double-click start.bat
echo ========================================================
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 0
