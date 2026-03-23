@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title WatermarkRemover-AI - LaMA Model Fix Tool

echo.
echo   =============================================
echo      LaMA Model Fix Tool
echo      This will reinstall iopaint and download
echo      the LaMA model
echo   =============================================
echo.

set PYTHON_EXE=python\python.exe

:: Check if Python exists
if not exist "%PYTHON_EXE%" (
    echo   [X] Python not found!
    echo       Please run setup.bat first
    pause
    exit /b 1
)

echo   [*] Step 1: Uninstalling existing iopaint...
"%PYTHON_EXE%" -m pip uninstall -y iopaint >nul 2>&1
echo   [OK] Uninstalled

echo.
echo   [*] Step 2: Installing iopaint dependencies...
"%PYTHON_EXE%" -m pip install pydantic typer einops omegaconf easydict yacs --no-cache-dir --force-reinstall
if errorlevel 1 (
    echo   [!] Warning: Some dependencies failed, trying one by one...
    "%PYTHON_EXE%" -m pip install pydantic --no-cache-dir --force-reinstall
    "%PYTHON_EXE%" -m pip install typer --no-cache-dir --force-reinstall
    "%PYTHON_EXE%" -m pip install einops --no-cache-dir --force-reinstall
    "%PYTHON_EXE%" -m pip install omegaconf --no-cache-dir --force-reinstall
    "%PYTHON_EXE%" -m pip install easydict --no-cache-dir --force-reinstall
    "%PYTHON_EXE%" -m pip install yacs --no-cache-dir --force-reinstall
)

:: Verify dependencies
"%PYTHON_EXE%" -c "import pydantic; import typer; import einops; import omegaconf; import easydict; import yacs" >nul 2>&1
if errorlevel 1 (
    echo   [X] Failed to install dependencies
    pause
    exit /b 1
)
echo   [OK] Dependencies installed

echo.
echo   [*] Step 3: Installing iopaint...
"%PYTHON_EXE%" -m pip install iopaint --no-cache-dir --force-reinstall
if errorlevel 1 (
    echo   [X] Failed to install iopaint
    pause
    exit /b 1
)

:: Verify iopaint
"%PYTHON_EXE%" -c "import iopaint; print('iopaint version:', iopaint.__version__)" 2>nul
if errorlevel 1 (
    echo   [!] Warning: iopaint installed but cannot import
    echo       Trying without dependencies...
    "%PYTHON_EXE%" -m pip install iopaint --no-deps --no-cache-dir --force-reinstall
    "%PYTHON_EXE%" -c "import iopaint" >nul 2>&1
    if errorlevel 1 (
        echo   [X] Failed to verify iopaint
        pause
        exit /b 1
    )
)
echo   [OK] iopaint installed

echo.
echo   [*] Step 4: Downloading LaMA model...
set LAMA_DIR=%USERPROFILE%\.cache\torch\hub\checkpoints
set LAMA_FILE=%LAMA_DIR%\big-lama.pt

:: Delete existing file if corrupted
if exist "%LAMA_FILE%" (
    echo       Removing existing file...
    del "%LAMA_FILE%"
)

if not exist "%LAMA_DIR%" mkdir "%LAMA_DIR%"

echo       Method 1: Using iopaint download command...
"%PYTHON_EXE%" -m iopaint download --model lama
if errorlevel 1 (
    echo       [!] iopaint download failed, trying direct download...

    echo       Method 2: Direct download from GitHub...
    powershell -Command "Write-Host 'Downloading LaMA model (196MB)...'; try { $ProgressPreference = 'SilentlyContinue'; Invoke-WebRequest -Uri 'https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt' -OutFile '%LAMA_FILE%' -UseBasicParsing -TimeoutSec 600; Write-Host 'Download complete!' } catch { Write-Host 'Download failed:' $_.Exception.Message; exit 1 }"

    if errorlevel 1 (
        echo       [!] Direct download also failed

        echo       Method 3: Trying alternative mirror...
        powershell -Command "try { $ProgressPreference = 'SilentlyContinue'; Invoke-WebRequest -Uri 'https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.pt' -OutFile '%LAMA_FILE%' -UseBasicParsing -TimeoutSec 600 } catch { exit 1 }"

        if errorlevel 1 (
            echo.
            echo   [X] All download methods failed!
            echo.
            echo   Manual download instructions:
            echo   1. Download from: https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt
            echo   2. Save to: %LAMA_FILE%
            echo.
            pause
            exit /b 1
        )
    )
)

:: Verify file exists and has reasonable size
if exist "%LAMA_FILE%" (
    for %%A in ("%LAMA_FILE%") do set LAMA_SIZE=%%~zA
    if !LAMA_SIZE! LSS 100000000 (
        echo   [!] Warning: File size is only !LAMA_SIZE! bytes (should be ~196MB)
        echo       File may be corrupted
    ) else (
        echo   [OK] LaMA model downloaded successfully (!LAMA_SIZE! bytes)
    )
) else (
    echo   [X] LaMA model file not found after download
    pause
    exit /b 1
)

echo.
echo   [*] Step 5: Verifying installation...
"%PYTHON_EXE%" -c "from iopaint.model_manager import ModelManager; print('ModelManager import: OK')" 2>nul
if errorlevel 1 (
    echo   [!] Warning: Cannot import ModelManager
    echo       The installation may still work, but verify by running the app
) else (
    echo   [OK] All components verified
)

echo.
echo   =============================================
echo      Fix completed!
echo   =============================================
echo.
echo   LaMA model location: %LAMA_FILE%
echo.
echo   You can now run the application with run.bat
echo.

pause
