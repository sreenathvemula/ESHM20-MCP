@echo off
REM ESHM20 / ESRM20 — Seismic Hazard & Risk Explorer (Streamlit UI)
REM
REM Double-click this file to launch the web interface in your browser.
REM Requires: the `opensees` conda environment with streamlit + anthropic.
REM   conda install -n opensees -c conda-forge streamlit anthropic
REM
REM The browser opens at http://localhost:8501.  Press Ctrl+C in this
REM window to stop the server when you're done.

setlocal
set "HERE=%~dp0"
cd /d "%HERE%"

echo.
echo =====================================================
echo   ESHM20 / ESRM20 - Seismic Hazard ^& Risk Explorer
echo =====================================================
echo.
echo   Launching the Streamlit interface...
echo   Your browser should open automatically.
echo   Press Ctrl+C in this window to stop the server.
echo.

C:\anaconda3\Scripts\conda.exe run -p C:\anaconda3\envs\opensees --no-capture-output streamlit run "%HERE%streamlit_app.py" --server.port=8501 --browser.gatherUsageStats=false

echo.
echo   Server stopped.  You may close this window.
pause
endlocal
