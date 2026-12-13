@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
python diag.py %1 >diag-%1.log 2>&1
exit /b %errorlevel%
