@echo off
rem Eyrov - one-click setup: environment, packages, model weights and a self-test.
rem Safe to run again: steps that are already done are skipped.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Eyrov - setup

echo.
echo   EYROV - one-click setup
echo   =======================
echo.

rem ---- 1. Python ---------------------------------------------------------------------------
echo   [1/5] Checking Python 3.10 or newer ...
set "SYSPY="
for %%P in (python py) do (
    if not defined SYSPY (
        %%P -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "SYSPY=%%P"
    )
)
if not defined SYSPY (
    echo   Python 3.10+ was not found. Install it from https://www.python.org/downloads/
    echo   and tick "Add python.exe to PATH" during installation, then run setup.bat again.
    pause
    exit /b 1
)
for /f "delims=" %%V in ('%SYSPY% --version') do echo         found %%V

rem ---- 2. Virtual environment --------------------------------------------------------------
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" (
    echo   [2/5] Environment .venv already exists - reusing it
) else (
    echo   [2/5] Creating the environment in .venv ...
    %SYSPY% -m venv .venv || goto fail
)
"%PY%" -m pip install --upgrade pip --quiet --disable-pip-version-check || goto fail

rem ---- 3. PyTorch (GPU build if an NVIDIA card is present) -----------------------------------
"%PY%" -c "import torch" >nul 2>&1
if not errorlevel 1 (
    echo   [3/5] PyTorch already installed - skipping
) else (
    where nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        echo   [3/5] NVIDIA GPU found - installing PyTorch with CUDA, about 2.5 GB, this takes a while ...
        "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --disable-pip-version-check || goto fail
    ) else (
        echo   [3/5] No NVIDIA GPU found - installing the CPU version of PyTorch ...
        "%PY%" -m pip install torch torchvision --disable-pip-version-check || goto fail
    )
)

rem ---- 4. Other packages and model weights ------------------------------------------------
echo   [4/5] Installing the other packages and downloading the YOLO26 pose models ...
"%PY%" -m pip install -r requirements.txt --quiet --disable-pip-version-check || goto fail
if not exist models mkdir models
"%PY%" -c "import torch; print('        GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none, running on CPU')"
pushd models
"%PY%" -c "from ultralytics import YOLO; [YOLO(w) for w in ('yolo26n-pose.pt', 'yolo26s-pose.pt')]" >nul 2>&1
popd
if not exist models\yolo26n-pose.pt (
    echo   Could not download the YOLO26 weights. Check the internet connection and run setup.bat again.
    goto fail
)

rem ---- 5. Self-test ---------------------------------------------------------------------------
echo   [5/5] Self-test: labelling people in samples\demo_input.mp4 ...
set PYTHONWARNINGS=ignore
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
"%PY%" scripts\run_video.py --source samples\demo_input.mp4 --save samples\setup_test_output.mp4 || goto fail
if not exist samples\setup_test_output.mp4 goto fail

echo.
echo   =====================================================================
echo    Setup finished. The self-test output is samples\setup_test_output.mp4
echo.
echo    demo.bat   live street camera, webcam or your own video
echo    train.bat  rebuild the dataset and retrain, with progress bars
echo   =====================================================================
echo.
set "OPEN="
set /p OPEN=  Open the demo menu now? [Y/N]: 
if /i "%OPEN%"=="Y" (
    endlocal
    call "%~dp0demo.bat"
    exit /b 0
)
pause
endlocal
exit /b 0

:fail
echo.
echo   *** Setup stopped because a step failed. Scroll up to see the error, fix it, ***
echo   *** and run setup.bat again - finished steps are skipped.                     ***
pause
endlocal
exit /b 1
