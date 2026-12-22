@echo off
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo No se encuentra el entorno virtual de LungVision.
    echo Consulta las instrucciones del README.md.
    pause
    exit /b 1
)

"%PY%" -m streamlit run src\lungvision_simple.py ^
--server.port=8503 ^
--server.address=127.0.0.1 ^
--browser.serverAddress=127.0.0.1 ^
--browser.gatherUsageStats=false ^
--client.toolbarMode=minimal ^
--theme.base=dark ^
--theme.primaryColor=#42dfc5 ^
--theme.backgroundColor=#0b1725 ^
--theme.secondaryBackgroundColor=#102638

if errorlevel 1 (
    pause
    exit /b 1
)

exit /b 0