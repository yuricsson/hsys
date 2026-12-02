@echo off
rem One-click build, tests, benchmarks and report for Windows.
setlocal
cd /d "%~dp0"

rem CUDA 13 cannot build for Maxwell, Pascal and Volta GPUs (e.g. GTX 10xx).
rem If CUDA 12.9 is installed, use it with the VS 2022 (14.44) C++ toolset.
set "CUDA12=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "TOOLSET="
if not exist "%CUDA12%\bin\nvcc.exe" goto find_compiler
echo Using CUDA 12.9
set "TOOLSET=-vcvars_ver=14.44"
set "PATH=%CUDA12%\bin;%PATH%"
set "CUDA_PATH=%CUDA12%"
set "CUDACXX=%CUDA12%\bin\nvcc.exe"
goto load_compiler

:find_compiler
where cl >nul 2>&1
if not errorlevel 1 goto have_compiler

:load_compiler
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_compiler
set "VSDIR="
if defined TOOLSET goto find_toolset
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto no_compiler
goto call_vcvars

:find_toolset
rem Choose the Visual Studio installation that contains the 14.44 toolset.
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -all -prerelease -products * -property installationPath`) do if exist "%%i\VC\Tools\MSVC\14.44.*" set "VSDIR=%%i"
if not defined VSDIR goto no_toolset

:call_vcvars
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" %TOOLSET% >nul
if not defined TOOLSET goto have_compiler
if not "%VCToolsVersion:~0,5%"=="14.44" goto bad_vcvars

:have_compiler
where cl >nul 2>&1
if errorlevel 1 goto no_compiler
where nvcc >nul 2>&1
if errorlevel 1 goto no_cuda

set "PY=py -3"
%PY% --version >nul 2>&1
if errorlevel 1 set "PY=python"
%PY% --version >nul 2>&1
if errorlevel 1 goto no_python

if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -q -r work1\scripts\requirements.txt
if errorlevel 1 goto failed
rem Use cmake and ninja from the system, otherwise get them with pip.
where cmake >nul 2>&1
if errorlevel 1 goto get_tools
where ninja >nul 2>&1
if errorlevel 1 goto get_tools
goto have_tools

:get_tools
echo Installing cmake and ninja into .venv ...
".venv\Scripts\python.exe" -m pip install -q "cmake>=3.31,<4" ninja
if errorlevel 1 goto failed
set "PATH=%~dp0.venv\Scripts;%PATH%"

:have_tools
rem A build directory configured with another compiler cannot be reused.
if exist build rmdir /s /q build
".venv\Scripts\python.exe" run.py %*
if errorlevel 1 goto failed

echo.
echo DONE. See report.docx in the results folder (work 2: results\work2)
explorer results
pause
exit /b 0

:no_compiler
echo ERROR: C++ compiler not found. Install Visual Studio Build Tools
echo with the "Desktop development with C++" workload.
goto failed
:no_toolset
echo ERROR: C++ toolset 14.44 not found. In the Visual Studio Installer add
echo "MSVC v143 - VS 2022 C++ x64/x86 build tools (v14.44)".
echo.
echo C++ toolsets installed now:
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -all -prerelease -products * -property installationPath`) do (echo %%i & dir /b "%%i\VC\Tools\MSVC")
goto failed
:bad_vcvars
echo ERROR: vcvars64.bat could not activate toolset 14.44 in
echo "%VSDIR%". Activated version: "%VCToolsVersion%"
goto failed
:no_cuda
echo ERROR: nvcc not found. Install the CUDA Toolkit and restart the PC.
goto failed
:no_python
echo ERROR: Python not found. Install it from python.org.
goto failed

:failed
echo.
echo FAILED. Copy the messages above or send the file results\log.txt
pause
exit /b 1
