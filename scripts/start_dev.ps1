# Launch both FastAPI backend (port 8000) and React Vite workbench (port 5173)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "Starting LLM-RecSys FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$Root\.venv\Scripts\python.exe" `
  -ArgumentList "-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
  -WorkingDirectory $Root -PassThru

Write-Host "Waiting for backend models to finish loading on GPU..." -ForegroundColor DarkCyan
$ready = $false
for ($i = 0; $i -lt 50; $i++) {
  try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/health" -UseBasicParsing -TimeoutSec 2
    if ($resp.StatusCode -eq 200) {
      $ready = $true
      break
    }
  } catch {
    Start-Sleep -Milliseconds 500
  }
}
if ($ready) {
  Write-Host "Backend ready!" -ForegroundColor Green
} else {
  Write-Host "Backend is still warming up; launching frontend anyway..." -ForegroundColor Yellow
}

Write-Host "Starting React Workbench on http://127.0.0.1:5173 ..." -ForegroundColor Green
$frontend = Start-Process -FilePath "npm.cmd" `
  -ArgumentList "run", "dev" `
  -WorkingDirectory "$Root\frontend" -PassThru

Write-Host ""
Write-Host "Workbench URL : http://127.0.0.1:5173" -ForegroundColor Yellow
Write-Host "API Docs URL  : http://127.0.0.1:8000/docs" -ForegroundColor Yellow
Write-Host "Press Ctrl+C to stop (remember to close spawned windows if needed)."

Wait-Process -Id $backend.Id, $frontend.Id
