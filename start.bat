@echo off
cd /d "%~dp0"
if not exist ".demo-env\Scripts\python.exe" (
    py -3.12 -m venv .demo-env || python -m venv .demo-env || goto fail
)
.demo-env\Scripts\python.exe -c "import pandas,numpy,pyarrow,streamlit,plotly" 2>nul
if errorlevel 1 .demo-env\Scripts\python.exe -m pip install -r Dashboard\requirements.txt
if errorlevel 1 goto fail
.demo-env\Scripts\python.exe -m streamlit run Dashboard/app.py --server.address localhost --server.headless false --browser.gatherUsageStats false
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check that Python 3.12 is installed and internet access is available for the first start.
pause
exit /b 1
