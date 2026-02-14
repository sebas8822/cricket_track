# setup_env.ps1
# Synchronize UV environment on Windows
Write-Host "Synchronizing UV environment..." -ForegroundColor Cyan
uv sync
Write-Host "Environment synchronized successfully." -ForegroundColor Green
