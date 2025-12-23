@echo off
chcp 65001 > nul
echo ============================================================
echo Starting SLM Server (LLaMA 3.2 1B + LoRA)
echo Port: 8002
echo ============================================================
echo.

cd /d "%~dp0"

echo [1/2] Activating Python environment...
REM Adjust this to your Python environment
REM If using conda: call conda activate your_env
REM If using venv: call venv\Scripts\activate

echo [2/2] Starting FastAPI server...
python slm_api.py

pause
