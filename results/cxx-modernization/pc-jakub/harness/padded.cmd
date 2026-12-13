@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++latest /EHsc /O2 /Ob2 /DNDEBUG /MD /Isrc-%1\include padded.cpp b-%1\pipeline_core.lib /Fo:b-%1\padded.obj /Fe:b-%1\padded.exe
exit /b %errorlevel%
