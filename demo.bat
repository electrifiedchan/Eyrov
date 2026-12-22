@echo off
rem Eyrov - live and video demos in a visible window.
rem   demo.bat            shows a menu
rem   demo.bat live       Abbey Road live camera
rem   demo.bat render     render the annotated demo videos
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Eyrov - demo
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Could not find the Python environment in .venv - see README.md for setup.
    pause
    exit /b 1
)
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set PYTHONWARNINGS=ignore
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set "LIVE_URL=https://www.youtube.com/live/zMCea32gpmg"

set "CHOICE=%~1"
if not "%CHOICE%"=="" goto %CHOICE%

:menu
cls
echo.
echo   EYROV - demos
echo   =============
echo.
echo   1  Live street camera, Abbey Road London   press q in the video window to stop
echo   2  Laptop webcam                            press q to stop
echo   3  Render the annotated demo videos         about 3 min
echo   4  Your own video file
echo.
set "CHOICE="
set /p CHOICE=  Type a number and press Enter: 
if "%CHOICE%"=="1" goto live
if "%CHOICE%"=="2" goto webcam
if "%CHOICE%"=="3" goto render
if "%CHOICE%"=="4" goto file
goto menu

:live
echo.
echo   Connecting to the live camera. Each person gets an ID, a box and a label.
echo   The detector runs at a larger size so small, distant people are found. Press q to stop.
echo.
"%PY%" scripts\run_video.py --source "%LIVE_URL%" --show --pose-model yolo26s-pose --imgsz 1280 --conf 0.15 --max-height 1080 --note "Live feed: EarthCam, Abbey Road, London"
goto end

:webcam
"%PY%" scripts\run_video.py --source 0 --show
goto end

:render
"%PY%" scripts\render_demo.py
goto end

:file
set /p VID=  Path to the video file: 
"%PY%" scripts\run_video.py --source "%VID%" --show --save reports\demo\my_video.mp4
echo   Saved to reports\demo\my_video.mp4
goto end

:end
echo.
pause
endlocal
