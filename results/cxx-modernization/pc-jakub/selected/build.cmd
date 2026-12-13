@echo off
setlocal
set "prior=%~dp0..\2026-11-24-act-as-the-test-sub-06b639e8"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "CUDA_PATH=%prior%\cuda"
set "ctools=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%CUDA_PATH%\bin;%ctools%\CMake\bin;%ctools%\Ninja;%~dp0..\2026-11-24-act-as-the-test-sub-db0c13b1\opencv\build\x64\vc16\bin;%PATH%"
set "v=%~1"
cmake -S src-%v% -B b-%v% -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPIPELINE_WITH_CUDA=ON -DPIPELINE_CUDA_ARCH=89 -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_FLAGS=-Xptxas=-v -DPIPELINE_WITH_OPENMP=OFF -DPIPELINE_WITH_MPI=OFF -DPIPELINE_WITH_VIDEO=OFF -DPIPELINE_WITH_LIVE=ON "-DOpenCV_DIR=%~dp0..\2026-11-24-act-as-the-test-sub-db0c13b1\opencv\build\x64\vc16\lib" -DBUILD_TESTING=ON "-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=%prior%\googletest-1.18.0" >config-%v%.log 2>&1
if errorlevel 1 exit /b 1
cmake --build b-%v% --parallel 1 --target pipeline pipeline_cuda pipeline_live pipeline_tests test_cuda >build-%v%.log 2>&1
if errorlevel 1 exit /b 2
ctest --test-dir b-%v% -j1 --output-on-failure --no-tests=error --output-junit "%~dp0ctest-%v%.xml" >test-%v%.log 2>&1
exit /b %errorlevel%
