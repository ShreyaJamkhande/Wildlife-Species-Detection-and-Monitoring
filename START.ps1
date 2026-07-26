#!/usr/bin/env pwsh
# PowerShell quick start script

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "Wildlife Monitoring System - Quick Start" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

# Check if venv exists
if (-Not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
}

# Activate venv
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1

# Check if torch is installed
$torchInstalled = python -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Installing dependencies... This may take a few minutes." -ForegroundColor Yellow
    Write-Host ""
    pip install --upgrade pip
    pip install torch torchvision opencv-python ultralytics PyQt6 sqlalchemy pyyaml colorlog numpy scipy scikit-learn filterpy albumentations
}

Write-Host ""
Write-Host "================================================" -ForegroundColor Green
Write-Host "Setup complete! Launching GUI..." -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
Write-Host ""

# Launch GUI
python run_gui.py

Read-Host -Prompt "Press Enter to exit"
