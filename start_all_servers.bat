@echo off
chcp 65001 > nul
echo ============================================================
echo Starting All Servers (SLM + RAG + Frontend)
echo ============================================================
echo.

cd /d "%~dp0"

echo [1/3] Starting SLM Server (port 8002)...
start "SLM Server" cmd /k "cd slm_server && python slm_api.py"
timeout /t 3 /nobreak > nul

echo [2/3] Starting RAG Backend (port 8001)...
start "RAG Backend" cmd /k "cd rag_project && python api_server_fastapi.py"
timeout /t 3 /nobreak > nul

echo [3/3] Starting Frontend (port 3000)...
start "Frontend" cmd /k "npm run dev:frontend"

echo.
echo ============================================================
echo All servers are starting!
echo ============================================================
echo SLM Server:    http://localhost:8002
echo RAG Backend:   http://localhost:8001
echo Frontend:      http://localhost:3000 or 3001
echo ============================================================
echo.
echo Press any key to exit this window (servers will keep running)
pause > nul
