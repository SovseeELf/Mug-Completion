@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "fp4_vs=%%i"
if not defined fp4_vs exit /b 1
call "%fp4_vs%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
pushd "%~dp0"
if not exist build mkdir build
pushd build
for /f "delims=" %%i in ('python -c "import torch,os;print(os.path.dirname(torch.__file__))"') do set "fp4_torch=%%i"
for /f "delims=" %%i in ('where nvcc.exe') do if not defined fp4_cuda for %%d in ("%%~dpi..") do set "fp4_cuda=%%~fd"
cl /nologo /std:c++17 /MD /EHsc /O2 /c ..\op.cpp /I"%fp4_torch%\include" /I"%fp4_cuda%\include" /Fo:fp4_op.obj || exit /b 1
nvcc -Xcompiler /MD -std=c++17 -O3 -arch=sm_120a -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -shared ..\linear.cu fp4_op.obj -o p6_nvfp4.dll -lcublasLt -L"%fp4_torch%\lib" -ltorch_cpu -lc10 -lc10_cuda
set "fp4_result=%ERRORLEVEL%"
popd
popd
exit /b %fp4_result%
