@echo off
chcp 65001 >nul
setlocal
cd /d %~dp0
set PYTHONIOENCODING=utf-8
set "PYTHON_EXE=D:\anaconda3\envs\edgecloud\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

echo ========================================
echo   边云协同系统 - Windows 本地启动
echo ========================================

"%PYTHON_EXE%" --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python 3.10+
    pause
    exit /b 1
)

if not exist .env (
    copy .env.example .env >nul
    echo [提示] 已生成 .env，请按需填写大模型 API Key
)

echo [1/4] 安装/检查依赖...
"%PYTHON_EXE%" -m pip install -r requirements-dev.txt
if errorlevel 1 (
    echo [错误] 依赖安装失败
    pause
    exit /b 1
)

echo [2/4] 启动云端 API: http://localhost:8000/docs
start "EdgeCloud-CloudAPI" /min cmd /k "cd /d %~dp0 && set PYTHONIOENCODING=utf-8 && %PYTHON_EXE% -m cloud.api.main"
timeout /t 4 /nobreak >nul

echo [3/4] 启动管理后端: http://localhost:9000
start "EdgeCloud-PlatformAPI" /min cmd /k "cd /d %~dp0 && set PYTHONIOENCODING=utf-8 && %PYTHON_EXE% platform/backend/main.py"
timeout /t 2 /nobreak >nul

echo [4/4] 启动管理前端: http://localhost:8501
"%PYTHON_EXE%" -m streamlit run platform/frontend/app.py --server.port 8501 --server.address 0.0.0.0
