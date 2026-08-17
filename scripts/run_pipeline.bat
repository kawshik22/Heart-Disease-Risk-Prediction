@echo off
setlocal
python -m src.download_data
if errorlevel 1 exit /b 1
python -m src.train_models
if errorlevel 1 exit /b 1
python -m src.evaluate
if errorlevel 1 exit /b 1
echo Pipeline completed.
