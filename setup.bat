@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==========================================================
echo   DriveGuard - cai dat moi truong phat trien
echo ==========================================================
echo.

set "PYEXE="
for %%P in (3.12 3.13 3.11) do (
    if not defined PYEXE (
        py -%%P -c "import sys" >nul 2>&1
        if not errorlevel 1 set "PYEXE=py -%%P"
    )
)
if not defined PYEXE (
    python -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE (
    echo [LOI] Khong tim thay Python. Cai Python 3.12 tu python.org roi chay lai.
    goto :fail
)

for /f "delims=" %%V in ('%PYEXE% -c "import sys;print(sys.version.split()[0])"') do set "PYVER=%%V"
echo [1/8] Python tim thay: %PYVER% (%PYEXE%)
echo %PYVER% | findstr /b "3.12" >nul
if errorlevel 1 (
    echo        Canh bao: du an duoc kiem chung tren Python 3.12, ban dang dung %PYVER%.
)
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
    if errorlevel 1 (
        echo [2/8] .venv chep tu may khac nen khong chay duoc, xoa de tao lai ...
        rmdir /s /q .venv
    )
)
if exist ".venv\Scripts\python.exe" (
    echo [2/8] Da co moi truong ao .venv, dung lai.
) else (
    echo [2/8] Tao moi truong ao .venv ...
    %PYEXE% -m venv .venv
    if errorlevel 1 goto :fail
)
set "PY=%CD%\.venv\Scripts\python.exe"
echo.

echo [3/8] Cap nhat pip, setuptools, wheel ...
"%PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 goto :fail
echo.

echo [4/8] Cai goi cho backend ...
"%PY%" -m pip install -r backend\requirements.txt --quiet
if errorlevel 1 goto :fail
echo.

echo [5/8] Cai goi cho edge client va mo hinh ...
"%PY%" -m pip install numpy==1.26.4 --quiet
if errorlevel 1 goto :fail
"%PY%" -m pip install mediapipe==0.10.21 protobuf==4.25.9 --quiet
if errorlevel 1 goto :fail
"%PY%" -m pip install --no-deps opencv-contrib-python-headless==4.13.0.92 --quiet
if errorlevel 1 goto :fail
"%PY%" -m pip install onnxruntime==1.24.4 onnx==1.17.0 pillow requests python-dotenv pytest pytest-timeout --quiet
if errorlevel 1 goto :fail
"%PY%" -m pip install torch==2.5.1 torchvision==0.20.1 --quiet
if errorlevel 1 goto :fail
"%PY%" -m pip install pandas==2.2.0 pyarrow==20.0.0 scikit-learn==1.4.2 matplotlib==3.8.2 huggingface-hub==0.35.3 --quiet
if errorlevel 1 goto :fail
echo.

echo [6/8] Kiem tra cac goi quan trong ...
"%PY%" -c "import numpy, cv2, mediapipe, onnxruntime, torch, fastapi, sqlalchemy; from mediapipe.python.solutions import face_mesh; print('    numpy', numpy.__version__); print('    opencv', cv2.__version__); print('    mediapipe', mediapipe.__version__); print('    onnxruntime', onnxruntime.__version__); print('    torch', torch.__version__); print('    fastapi', fastapi.__version__)"
if errorlevel 1 (
    echo [LOI] Mot trong cac goi khong nap duoc. Xem thong bao ben tren.
    goto :fail
)
"%PY%" -c "import sys; sys.path.insert(0, '.'); from dgcore.constants import DEFAULT_SETTINGS, EVENT_TYPES; print('    dgcore:', len(EVENT_TYPES), 'loai su kien,', len(DEFAULT_SETTINGS), 'nguong')"
if errorlevel 1 goto :fail
echo.

echo [7/8] Cai goi giao dien web ...
where npm >nul 2>&1
if errorlevel 1 (
    echo        Bo qua: khong tim thay npm. Cai Node.js 20 tro len neu can chay web.
) else (
    pushd frontend
    call npm install --no-fund --no-audit
    if errorlevel 1 (
        popd
        goto :fail
    )
    call npx playwright install chromium
    popd
)
echo.

echo [8/8] Kiem tra ket noi MySQL cong 3306 ...
"%PY%" -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('127.0.0.1', 3306)); s.close(); print('    MySQL dang chay')" 2>nul
if errorlevel 1 (
    echo        Khong ket noi duoc MySQL. Mo MySQL 8 roi chay: setup.bat seed
) else (
    if /i "%~1"=="seed" (
        echo        Tao du lieu mau ...
        pushd backend
        "%PY%" -m app.seed
        if errorlevel 1 (
            popd
            goto :fail
        )
        popd
    ) else (
        echo        Muon tao du lieu mau thi chay: setup.bat seed
    )
)
echo.

echo ==========================================================
echo   Cai dat xong. Cac lenh chay du an:
echo.
echo   Backend     : run.bat backend
echo   Frontend    : run.bat frontend
echo   Edge client : run.bat edge
echo   Kiem thu    : run.bat test
echo.
echo   Neu dung Git Bash thi phai doi dau \ thanh / , vi du:
echo     cd backend ^&^& ../.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000
echo.
echo   Tai khoan mac dinh nam trong taikhoan.txt
echo ==========================================================
echo.
pause
exit /b 0

:fail
echo.
echo ==========================================================
echo   CAI DAT THAT BAI. Doc dong [LOI] hoac thong bao pip ben tren.
echo ==========================================================
echo.
pause
exit /b 1
