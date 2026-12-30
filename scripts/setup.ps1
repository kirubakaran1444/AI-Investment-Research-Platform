# Setup script for Windows PowerShell (uses Python 3.12 if available)
$ErrorActionPreference = "Stop"

Write-Host "=== AI Investment Research Synthesis — Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example"
}

if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
    Write-Host "Created virtual environment (.venv)"
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip."
}

& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install project dependencies."
}

Write-Host "Ingesting synthetic sample documents..." -ForegroundColor Green
& .\.venv\Scripts\python.exe scripts\ingest_sample_data.py
if ($LASTEXITCODE -ne 0) {
    throw "Failed to ingest synthetic sample documents."
}

Write-Host "Setup complete! Run .\scripts\start.ps1 to launch." -ForegroundColor Cyan
