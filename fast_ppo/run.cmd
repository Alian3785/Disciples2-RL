@echo off
setlocal
set "OPENBLAS_NUM_THREADS=1"
python -B "%~dp0train.py" %*
exit /b %errorlevel%
