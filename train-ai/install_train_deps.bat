@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "ROOT=%CD%"
set "PYTHONIOENCODING=utf-8"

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
    echo [LOI] Khong tim thay Python. Cai Python 3.12 tu python.org, nho tick "Add python.exe to PATH".
    pause
    exit /b 1
)
"%PY%" -c "import sys;print(sys.version.split()[0])" > "%TEMP%\dg_pyver.txt"
set /p PYVER=<"%TEMP%\dg_pyver.txt"
del "%TEMP%\dg_pyver.txt" >nul 2>&1
echo ==========================================================
echo   Cai thu vien huan luyen AI (che do %MODE%)
echo   Python: %PY% (%PYVER%)
echo ==========================================================
echo %PYVER% | findstr /b "3.12" >nul
if errorlevel 1 echo [CANH BAO] Du an kiem chung tren Python 3.12, ban dang dung %PYVER%.
echo.

echo [1/5] Cap nhat pip ...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :failed
echo.

echo [2/5] Cai torch ...
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo        Khong thay card NVIDIA, cai torch ban CPU. Huan luyen se rat cham.
    "%PY%" -m pip install torch==2.5.1 torchvision==0.20.1
    if errorlevel 1 goto :failed
    goto :step3
)
"%PY%" -c "import sys,torch;sys.exit(0 if torch.version.cuda and torch.__version__.startswith('2.5.1') else 1)" >nul 2>&1
if not errorlevel 1 (
    echo        Da co torch 2.5.1 ban CUDA, bo qua.
    goto :step3
)
echo        Thay card NVIDIA, cai torch 2.5.1 ban CUDA 12.1 (khoang 2,5 GB) ...
"%PY%" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
if errorlevel 1 goto :failed

:step3
echo.
set "EXTRA_PKGS="
if /i "%MODE%"=="day-du" set "EXTRA_PKGS=transformers==4.50.0 accelerate==1.8.1"
echo [3/5] Cai thu vien huan luyen va detector ...
"%PY%" -m pip install torch==2.5.1 torchvision==0.20.1 numpy==1.26.4 pandas==2.2.0 pyarrow==20.0.0 requests scikit-learn==1.4.2 matplotlib==3.8.2 huggingface-hub==0.35.3 onnx==1.17.0 onnxruntime==1.24.4 mediapipe==0.10.21 protobuf==4.25.9 opencv-python==4.11.0.86 opencv-contrib-python==4.11.0.86 opencv-python-headless==4.11.0.86 ultralytics==8.3.86 albumentations==2.0.8 %EXTRA_PKGS%
if errorlevel 1 goto :failed
"%PY%" -m pip install --no-deps --force-reinstall opencv-contrib-python-headless==4.13.0.92
if errorlevel 1 goto :failed
echo.
echo        Luu y: dong "ERROR: ... opencv-contrib-python-headless requires numpy>=2" o tren la binh thuong.
echo        Du an co y giu numpy 1.26.4 cho mediapipe va pandas; opencv 4.13 van chay duoc voi numpy nay.
echo.

echo [4/5] insightface cho che do day-du ...
if /i "%MODE%"=="day-du" (
    "%PY%" -m pip install insightface==0.7.3
    if errorlevel 1 (
        echo [CANH BAO] Khong cai duoc insightface. Thuong do thieu Microsoft C++ Build Tools:
        echo            https://visualstudio.microsoft.com/visual-cpp-build-tools/
        echo            Chi anh huong buoc dung lai du lieu yawn o che do day-du.
    )
    "%PY%" -m pip install numpy==1.26.4 protobuf==4.25.9
) else (
    echo        Bo qua. Chay "install_train_deps.bat day-du" neu can tai va dung lai du lieu.
)
echo.

echo [5/5] Kiem tra ...
"%PY%" -c "import torch, torchvision, onnx, onnxruntime, numpy, pandas, sklearn, matplotlib, cv2, ultralytics, albumentations, mediapipe; print('    torch', torch.__version__, '| GPU:', torch.cuda.is_available()); print('    numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__, '| ultralytics', ultralytics.__version__, '| cv2', cv2.__version__)"
if errorlevel 1 goto :failed
"%PY%" -c "from mediapipe.python.solutions import face_mesh; print('    mediapipe face_mesh OK')"
if errorlevel 1 goto :failed

echo.
echo ==========================================================
echo   Cai dat xong. Chay huan luyen bang cac file trong train-ai\
echo ==========================================================
pause
exit /b 0

:failed
echo.
echo [LOI] Cai dat that bai. Doc thong bao pip ben tren.
pause
exit /b 1

:usage
echo Cach dung: install_train_deps.bat [nhanh^|day-du]
echo   nhanh   cai thu vien de huan luyen tren du lieu da xu ly san (mac dinh)
echo   day-du  cai them transformers, insightface de tai va dung lai du lieu
exit /b 1
