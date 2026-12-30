# Health check for local API and Ollama
try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 5
    Write-Host "FastAPI Health: $($health.status)" -ForegroundColor Green
} catch {
    Write-Host "FastAPI Health: OFFLINE" -ForegroundColor Red
}

try {
    $ollama = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
    Write-Host "Ollama: ONLINE ($($ollama.models.Count) models)" -ForegroundColor Green
} catch {
    Write-Host "Ollama: OFFLINE (app will use extractive fallback)" -ForegroundColor Yellow
}
