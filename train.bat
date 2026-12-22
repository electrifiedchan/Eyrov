@echo off
rem Eyrov - run the training pipeline in a visible window with progress bars.
rem   train.bat                 shows a menu
rem   train.bat motion video    runs the named steps: data, images, motion, video
setlocal EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
title Eyrov - training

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

set "STEPS=%*"
if not "%STEPS%"=="" goto run

:menu
cls
echo.
echo   EYROV - Standing vs Walking
echo   ===========================
echo.
echo   1  Build the dataset         about 5 min
echo   2  Train the image models    about 25 min
echo   3  Train the motion model    about 5 min
echo   4  Test on video clips       about 3 min
echo   5  Everything, 1 to 4        about 40 min
echo.
set "CHOICE="
set /p CHOICE=  Type a number and press Enter: 
if "%CHOICE%"=="1" set "STEPS=data"
if "%CHOICE%"=="2" set "STEPS=images"
if "%CHOICE%"=="3" set "STEPS=motion"
if "%CHOICE%"=="4" set "STEPS=video"
if "%CHOICE%"=="5" set "STEPS=data images motion video"
if "%STEPS%"=="" goto menu

:run
if not exist reports mkdir reports
> reports\last_run.txt echo STARTED %date% %time% steps: %STEPS%
set TOTAL=0
for %%S in (%STEPS%) do set /a TOTAL+=1
set N=0
set FAILED=0
set "T0=%time%"
for %%S in (%STEPS%) do (
    set /a N+=1
    call :step_%%S
    if errorlevel 1 (
        set FAILED=1
        goto finish
    )
)
goto finish

rem ------------------------------------------------------------------------------------------
:step_data
call :header "Build the dataset" "The pose model finds every person in the videos. We keep only clear full-body shots" "and crop them: 100 standing and 100 walking for training, plus the outside test images."
"%PY%" scripts\build_dataset.py
goto step_done

:step_images
call :header "Train the image models" "Six models learn Standing vs Walking from single photos. Each is tested on people it never saw" "- 5 rounds, the home test - and then on brand-new footage, the outside test."
"%PY%" scripts\train_eval.py
goto step_done

:step_motion
call :header "Train the motion model" "Instead of one photo, this model watches about 1 second of each person's legs." "Walking legs swing open and closed; standing legs stay still."
"%PY%" scripts\train_motion.py
goto step_done

:step_video
call :header "Test on video clips" "The full video pipeline runs on 7 clips it never trained on. We compare: one frame only," "motion only, both combined, and the final smoothed label that the demo shows."
"%PY%" scripts\eval_video.py
goto step_done

:header
set "CUR=%~1"
echo.
echo ==========================================================================================
echo   STEP %N% of %TOTAL%: %~1
echo   %~2
echo   %~3
echo   Started at %time%
echo ==========================================================================================
>> reports\last_run.txt echo RUNNING %~1 %time%
exit /b 0

:step_done
set RC=%errorlevel%
if "%RC%"=="0" (
    >> reports\last_run.txt echo OK %CUR% %time%
    echo.
    echo   Finished: %CUR% at %time%
) else (
    >> reports\last_run.txt echo FAILED %CUR% exit code %RC% %time%
    echo.
    echo   *** FAILED: %CUR% - exit code %RC%. Scroll up to see the error. ***
)
exit /b %RC%

rem ------------------------------------------------------------------------------------------
:finish
echo.
echo ==========================================================================================
echo   RESULTS   started %T0%, ended %time%
echo ==========================================================================================
if exist reports\results.md (
    echo.
    echo   Image models - accuracy on unseen KTH people, and on new footage:
    echo.
    type reports\results.md
)
if exist reports\video_results.md (
    echo.
    echo   Video pipeline - share of correct frames per clip:
    echo.
    type reports\video_results.md
)
>> reports\last_run.txt echo DONE failed=%FAILED% %time%
echo.
if "%FAILED%"=="1" (echo   One step failed - see the messages above.) else (echo   All steps finished.)
echo.
pause
endlocal
