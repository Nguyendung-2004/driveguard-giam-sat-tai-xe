@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [LOI] Chua co moi truong ao. Chay setup.bat truoc.
    pause
    exit /b 1
)
"%PY%" -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo [LOI] .venv chep tu may khac nen khong chay duoc. Chay lai setup.bat de tao lai.
    pause
    exit /b 1
)

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=backend"
set "PORT=%~2"
if "%PORT%"=="" set "PORT=8000"

if /i "%TARGET%"=="backend" goto :backend
if /i "%TARGET%"=="frontend" goto :frontend
if /i "%TARGET%"=="edge" goto :edge
if /i "%TARGET%"=="camera" goto :camera
if /i "%TARGET%"=="seed" goto :seed
if /i "%TARGET%"=="test" goto :test
goto :usage

:camera
echo Mo camera truc tiep (webcam 0), khong can backend. Nhan q hoac dong cua so de thoat
cd edge-client
"%PY%" -m edge_client.main --source 0 --no-backend --threads 4 --require-driver
goto :end

:backend
echo Chay backend tai http://127.0.0.1:%PORT% (Ctrl+C de dung)
cd backend
"%PY%" -m uvicorn app.main:app --host 0.0.0.0 --port %PORT%
goto :end

:frontend
where npm >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay npm. Cai Node.js 20 tro len.
    pause
    exit /b 1
)
echo Chay giao dien web tai http://localhost:5173 (Ctrl+C de dung)
cd frontend
call npm run dev
goto :end

:edge
echo Chay edge client voi webcam 0, gui du lieu ve cong %PORT%
cd edge-client
"%PY%" -m edge_client.main --source 0 --api http://127.0.0.1:%PORT% --threads 4
goto :end

:seed
echo Tao du lieu mau trong MySQL
cd backend
"%PY%" -m app.seed
pause
goto :end

:test
echo Chay kiem thu backend va edge client
set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cd backend
"%PY%" -m pytest -q
cd ..\edge-client
"%PY%" -m pytest tests -q
pause
goto :end

:usage
echo Cach dung: run.bat [backend^|frontend^|edge^|camera^|seed^|test] [cong]
echo.
echo   run.bat                  chay backend o cong 8000
echo   run.bat backend 8001     chay backend o cong 8001
echo   run.bat frontend         chay giao dien web
echo   run.bat edge             chay edge client voi webcam
echo   run.bat camera           mo camera truc tiep, khong can backend
echo   run.bat seed             tao du lieu mau
echo   run.bat test             chay kiem thu
pause
exit /b 1

:end
exit /b 0
