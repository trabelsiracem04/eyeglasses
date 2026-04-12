@echo off
REM Virtual Glasses Try-On - Backend Startup Script

echo.
echo ============================================================
echo VIRTUAL GLASSES TRY-ON - BACKEND
echo ============================================================
echo.

REM Activate virtual environment
call .venv314\Scripts\activate.bat

REM Start FastAPI server
echo [*] Starting FastAPI server on http://localhost:8000
echo [*] API Documentation: http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop the server
echo.

cd web\backend
python app.py
