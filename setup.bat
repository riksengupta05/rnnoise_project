@echo off
setlocal
cd /d "%~dp0"
echo Creating virtual environment and installing requirements...
if not exist "venv\Scripts\python.exe" (
    python -m venv venv || goto :fail
)
"venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
"venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
echo.
echo Done. Try:  venv\Scripts\python src\denoise.py rnnoise_model.pt test_noisy.wav out.wav
pause
exit /b 0

:fail
echo Setup failed. See the error above.
pause
exit /b 1
