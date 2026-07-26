@echo off
REM Quick start script for Wildlife Monitoring System

echo ================================================
echo Wildlife Monitoring System - Quick Start
echo ================================================
echo.

REM Check if venv exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate venv
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Check if dependencies are installed
python -c "import torch" 2>nul
if errorlevel 1 (
    echo.
    echo Installing dependencies... This may take a few minutes.
    echo.
    pip install --upgrade pip
    pip install torch torchvision opencv-python ultralytics PyQt6 sqlalchemy pyyaml colorlog numpy scipy scikit-learn filterpy albumentations
)

echo.
echo ================================================
echo Setup complete! Launching GUI...
echo ================================================
echo.

REM Launch GUI
python run_gui.py

pause
