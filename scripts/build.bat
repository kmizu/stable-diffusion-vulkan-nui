@echo off
setlocal EnableExtensions
cd /d "%~dp0.."
if /i "%~1"=="--runtime-only" goto runtime
if defined JAVA25_HOME if exist "%JAVA25_HOME%\bin\javac.exe" set "JAVA_HOME=%JAVA25_HOME%"
if defined SDFX_VULKAN_JAVA for %%J in ("%SDFX_VULKAN_JAVA%") do if exist "%%~dpJjavac.exe" for %%H in ("%%~dpJ..") do set "JAVA_HOME=%%~fH"
if defined JAVA_HOME set "PATH=%JAVA_HOME%\bin;%PATH%"
where sbt >nul 2>nul
if errorlevel 1 (
  >&2 echo [sdfx] Install sbt and a JDK 25, then run scripts\build.bat again.
  exit /b 1
)
rem The sbt 2 thin client joins unquoted tasks into one command.
call sbt -batch ui/assembly
if errorlevel 1 exit /b 1
call sbt -batch vulkanWorker/assembly
if errorlevel 1 exit /b 1
if /i "%~1"=="--jars-only" exit /b 0

:runtime
set "SDFX_PS=pwsh.exe"
where pwsh.exe >nul 2>nul
if errorlevel 1 set "SDFX_PS=powershell.exe"
"%SDFX_PS%" -NoProfile -NonInteractive -File "%~dp0prepare_vulkan_runtime.ps1"
exit /b %ERRORLEVEL%
