@echo off
REM Frontend startup script for Glasses Try-On Web Platform
REM Starts Vite dev server on http://localhost:5173

echo.
echo ========================================
echo Glasses Try-On - Frontend Server
echo ========================================
echo.

cd /d "%~dp0web\frontend"

if not exist "node_modules" (
    echo Installing dependencies first...
    call npm install
    echo.
)

echo Starting Vite dev server...
echo Frontend will be available at: http://localhost:5173
echo.
echo Press Ctrl+C to stop the server
echo.

call npm run dev
