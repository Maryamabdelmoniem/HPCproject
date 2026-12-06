@echo off
REM Builds the three versions with MSVC into bin\
REM   bin\bgsub_seq.exe   sequential
REM   bin\bgsub_omp.exe   OpenMP
REM   bin\bgsub_mpi.exe   MPI (needs the Microsoft MPI SDK: MSMPI_INC / MSMPI_LIB64)
setlocal
cd /d "%~dp0"

where cl >nul 2>nul
if not errorlevel 1 goto :have_cl
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "VSDIR=%%i"
if not exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" goto :no_cl
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
goto :have_cl
:no_cl
echo Could not find cl.exe or Visual Studio. Open an "x64 Native Tools Command Prompt for VS".
exit /b 1
:have_cl

if not exist bin mkdir bin
if not exist build mkdir build
set "FLAGS=/nologo /O2 /EHsc /std:c++17 /W3 /D_CRT_SECURE_NO_WARNINGS /Fobuild\ /Fdbuild\"

echo === sequential ===
cl %FLAGS% src\bgsub_seq.cpp /Fe:bin\bgsub_seq.exe || exit /b 1

echo === OpenMP ===
cl %FLAGS% /openmp src\bgsub_omp.cpp /Fe:bin\bgsub_omp.exe || exit /b 1

echo === MPI ===
if "%MSMPI_INC%"=="" (
    echo MSMPI_INC is not set: install the Microsoft MPI SDK ^(msmpisdk.msi^) and runtime ^(msmpisetup.exe^),
    echo then open a new terminal and run build.bat again. Skipping the MPI build.
    exit /b 0
)
cl %FLAGS% /I"%MSMPI_INC%." /I"%MSMPI_INC%\x64" src\bgsub_mpi.cpp /Fe:bin\bgsub_mpi.exe /link /LIBPATH:"%MSMPI_LIB64%." msmpi.lib || exit /b 1

echo Build OK.
