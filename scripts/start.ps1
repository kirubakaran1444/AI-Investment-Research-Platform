# Start FastAPI backend and Streamlit frontend on Windows
$ErrorActionPreference = "Stop"

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 first."
}

Start-Process $py -ArgumentList "-m", "uvicorn", "investment_research.api.main:app", "--host", "127.0.0.1", "--port", "8000"
Start-Sleep -Seconds 2
Start-Process $py -ArgumentList "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8501"

Write-Host "FastAPI:   http://127.0.0.1:8000/docs" -ForegroundColor Green
Write-Host "Streamlit: http://127.0.0.1:8501" -ForegroundColor Green
