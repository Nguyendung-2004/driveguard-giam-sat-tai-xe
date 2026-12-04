@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "ROOT=%CD%"
set "HERE=%~dp0"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=nhanh"
if /i "%MODE%"=="nhanh" goto :check_option
if /i "%MODE%"=="day-du" goto :check_option
goto :usage

:check_option
set "SKIP_BS="
if "%~2"=="" goto :start
if /i "%~2"=="bo-behavior" (
    set "SKIP_BS=1"
    goto :start
)
goto :usage

:start
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%t"
set "BACKUP=%ROOT%\train-ai\sao-luu\%STAMP%"
robocopy "%ROOT%\ai-model\models" "%BACKUP%" /E /XD _archive /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
    echo [LOI] Khong sao luu duoc ai-model\models.
    pause
    exit /b 1
)
echo ==========================================================
echo   Huan luyen lan luot ca 4 nhom mo hinh (che do %MODE%)
echo   Bat dau: %DATE% %TIME%
echo   Mo hinh cu da sao luu vao %BACKUP%
echo ==========================================================

set "DG_BACKUP=%BACKUP%"
set "DG_NO_PAUSE=1"
set "R1=chua chay"
set "R2=chua chay"
set "R3=chua chay"
set "R4=bo qua"

echo.
echo ##########  [1/4] eye_state  ##########
call "%HERE%train_eye_state.bat" %MODE%
if errorlevel 1 (set "R1=LOI") else (set "R1=OK")
echo eye_state: %R1% - %TIME%

echo.
echo ##########  [2/4] yawn  ##########
call "%HERE%train_yawn.bat" %MODE%
if errorlevel 1 (set "R2=LOI") else (set "R2=OK")
echo yawn: %R2% - %TIME%

echo.
echo ##########  [3/4] dms_objects  ##########
call "%HERE%train_dms_objects.bat" %MODE%
if errorlevel 1 (set "R3=LOI") else (set "R3=OK")
echo dms_objects: %R3% - %TIME%

echo.
if defined SKIP_BS (
    echo ##########  [4/4] behavior + smoking: bo qua theo yeu cau  ##########
    goto :summary
)
echo ##########  [4/4] behavior + smoking  ##########
call "%HERE%train_behavior_smoking.bat" %MODE%
if errorlevel 1 (set "R4=LOI") else (set "R4=OK")
echo behavior + smoking: %R4% - %TIME%

:summary
echo.
echo ==========================================================
echo   TONG KET  (ket thuc %DATE% %TIME%)
echo     [1] eye_state          : %R1%
echo     [2] yawn               : %R2%
echo     [3] dms_objects        : %R3%
echo     [4] behavior + smoking : %R4%
echo   Mo hinh moi: ai-model\models   So lieu: ai-model\reports
echo   Mo hinh cu : %BACKUP%
echo ==========================================================
set "FAILED="
if "%R1%"=="LOI" set "FAILED=1"
if "%R2%"=="LOI" set "FAILED=1"
if "%R3%"=="LOI" set "FAILED=1"
if "%R4%"=="LOI" set "FAILED=1"
if defined FAILED (
    echo Co buoc bi LOI: keo len xem thong bao, sua roi chay rieng file train_*.bat cua buoc do.
    pause
    exit /b 1
)
pause
exit /b 0

:usage
echo Cach dung: train_all.bat [nhanh^|day-du] [bo-behavior]
echo   nhanh        dung du lieu da xu ly san (mac dinh)
echo   day-du       tai va dung lai du lieu truoc khi huan luyen (rat lau)
echo   bo-behavior  khong huan luyen behavior + smoking (dang tat o edge client)
echo Chay lan luot: eye_state, yawn, dms_objects, behavior + smoking.
echo Buoc nao loi thi bo qua va chay tiep buoc sau, cuoi cung in bang tong ket.
exit /b 1
