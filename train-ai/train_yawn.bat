@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "ROOT=%CD%"
set "PYTHONIOENCODING=utf-8"
set "TF_CPP_MIN_LOG_LEVEL=3"
set "GLOG_minloglevel=2"
set "MODULES=torch, torchvision, onnx, onnxruntime, numpy, pandas, sklearn, matplotlib, cv2"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=nhanh"
if /i "%MODE%"=="nhanh" goto :find_python
if /i "%MODE%"=="day-du" goto :find_python
goto :usage

:find_python
set "PY="
if exist "%ROOT%\.venv\Scripts\python.exe" (
    "%ROOT%\.venv\Scripts\python.exe" -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY=%ROOT%\.venv\Scripts\python.exe"
)
if not defined PY for /f "delims=" %%e in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%e"
if not defined PY for /f "delims=" %%e in ('py -3.12 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%e"
if not defined PY for /f "delims=" %%e in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%e"
if not defined PY (
    echo [LOI] Khong chay duoc Python cua .venv va khong tim thay lenh python / py.
    echo Cai Python 3.12 tu python.org, hoac xoa thu muc .venv roi chay lai setup.bat.
    if not defined DG_NO_PAUSE pause
    exit /b 1
)
echo Dung Python: %PY%
"%PY%" -c "import %MODULES%" >nul 2>&1
if errorlevel 1 (
    echo [LOI] Python nay thieu thu vien. Can co: %MODULES%
    echo Chay file train-ai\install_train_deps.bat de cai.
    echo Chi tiet loi:
    "%PY%" -c "import %MODULES%"
    if not defined DG_NO_PAUSE pause
    exit /b 1
)
"%PY%" -c "import sys,torch;sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 echo [CANH BAO] torch khong thay GPU CUDA, huan luyen tren CPU se rat cham.

if defined DG_BACKUP (
    set "BACKUP=%DG_BACKUP%"
    goto :train
)
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%t"
set "BACKUP=%ROOT%\train-ai\sao-luu\%STAMP%"
robocopy "%ROOT%\ai-model\models" "%BACKUP%" /E /XD _archive /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
    echo [LOI] Khong sao luu duoc ai-model\models.
    if not defined DG_NO_PAUSE pause
    exit /b 1
)
echo Da sao luu mo hinh hien tai vao %BACKUP%

:train
echo.
echo === Huan luyen yawn 3.0.0 (che do %MODE%) ===
echo Du lieu: yawning-people + bigamma + DMD (video tai xe that, tu tai khoang 5,8 GB neu chua co)
cd ai-model\src\face
if /i "%MODE%"=="day-du" (
    "%PY%" build_yawn_v2.py
    if errorlevel 1 goto :failed
    "%PY%" prepare_dmd.py --workers 3
    if errorlevel 1 goto :failed
    "%PY%" build_dmd_splits.py
    if errorlevel 1 goto :failed
)
if not exist "%ROOT%\ai-model\data\processed\dmd\cache\dmd_yawn_train_96x96.npz" (
    "%PY%" prepare_dmd.py --workers 3
    if errorlevel 1 goto :failed
    "%PY%" build_dmd_splits.py
    if errorlevel 1 goto :failed
)
for %%a in (small_cnn mobilenet_v3_small resnet18) do (
    echo.
    echo --- Kien truc %%a ---
    "%PY%" train_yawn_v3.py --arch %%a --batch-size 128
    if errorlevel 1 goto :failed
)
"%PY%" export_eval_yawn_v3.py --force --publish
if errorlevel 1 goto :failed
"%PY%" verify_specs.py --names yawn
if errorlevel 1 goto :failed
"%PY%" verify_v2_sources.py --names yawn
if errorlevel 1 goto :failed
"%PY%" evaluate_eye_dmd.py
if errorlevel 1 goto :failed
goto :done

:usage
echo Cach dung: train_yawn.bat [nhanh^|day-du]
echo   nhanh   dung du lieu da dung (tu tai va xu ly DMD neu chua co), huan luyen 3 kien truc roi xuat ONNX (mac dinh)
echo   day-du  dung lai tap du lieu yawn_v2 va DMD roi moi huan luyen
exit /b 1

:failed
echo.
echo [LOI] Huan luyen dung giua chung. Mo hinh cu con trong %BACKUP%
if not defined DG_NO_PAUSE pause
exit /b 1

:done
echo.
echo Hoan tat. Mo hinh moi nam trong ai-model\models, so lieu trong ai-model\reports.
if not defined DG_NO_PAUSE pause
exit /b 0
