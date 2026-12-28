@echo off
rem Stable Diffusion NUI launcher. Prints nothing to stdout itself (MCP stdio mode uses stdout).
setlocal EnableExtensions
cd /d "%~dp0"

set "SDFX_JAVA="
if defined SDFX_VULKAN_JAVA if exist "%SDFX_VULKAN_JAVA%" set "SDFX_JAVA=%SDFX_VULKAN_JAVA%"
if not defined SDFX_JAVA if defined JAVA25_HOME if exist "%JAVA25_HOME%\bin\java.exe" set "SDFX_JAVA=%JAVA25_HOME%\bin\java.exe"
if not defined SDFX_JAVA if defined JAVA_HOME if exist "%JAVA_HOME%\bin\java.exe" (
  echo "%JAVA_HOME%" | findstr /c:"25" >nul && set "SDFX_JAVA=%JAVA_HOME%\bin\java.exe"
)
if not defined SDFX_JAVA for /d %%D in ("C:\dev\Java\jdk-25*" "C:\Program Files\Java\jdk-25*" "C:\Program Files\Eclipse Adoptium\jdk-25*") do (
  if exist "%%~fD\bin\java.exe" set "SDFX_JAVA=%%~fD\bin\java.exe"
)
if not defined SDFX_JAVA if defined JAVA_HOME if exist "%JAVA_HOME%\bin\java.exe" set "SDFX_JAVA=%JAVA_HOME%\bin\java.exe"
if not defined SDFX_JAVA for /f "delims=" %%J in ('where java 2^>nul') do if not defined SDFX_JAVA set "SDFX_JAVA=%%J"
if not defined SDFX_JAVA (
  >&2 echo [sdfx] Java 25 or newer was not found. Install a JDK 25+ and set JAVA_HOME or add java to PATH.
  exit /b 1
)

set "SDFX_VER="
for /f "tokens=1,2,3" %%A in ('"%SDFX_JAVA%" -version 2^>^&1') do if /i "%%B"=="version" if not defined SDFX_VER set "SDFX_VER=%%~C"
set "SDFX_MAJOR="
for /f "tokens=1 delims=." %%M in ("%SDFX_VER%") do set "SDFX_MAJOR=%%M"
set /a SDFX_MAJORN=0
if defined SDFX_MAJOR set /a SDFX_MAJORN=%SDFX_MAJOR% 2>nul
if %SDFX_MAJORN% LSS 25 (
  >&2 echo [sdfx] Java 25 or newer is required ^(found "%SDFX_VER%" at %SDFX_JAVA%^).
  exit /b 1
)

set "SDFX_MCP="
set "SDFX_DRY_RUN="
for %%A in (%*) do (
  if /i "%%~A"=="--mcp" set "SDFX_MCP=1"
  if /i "%%~A"=="--dry-run" set "SDFX_DRY_RUN=1"
)

set "SDFX_JAR=%~dp0target\stable-diffusion-nui.jar"
if not exist "%SDFX_JAR%" goto build
if defined SDFX_DRY_RUN goto launch
if exist "%~dp0target\vulkan-worker.jar" goto runtime
:build
>&2 echo [sdfx] Building the desktop and Vulkan worker jars...
for %%J in ("%SDFX_JAVA%") do for %%H in ("%%~dpJ..") do set "JAVA_HOME=%%~fH"
call "%~dp0scripts\build.bat" --jars-only 1>&2
if errorlevel 1 exit /b 1

:runtime
if defined SDFX_DRY_RUN goto launch
if defined SDFX_VULKAN_LIBRARY_DIR goto launch
for %%F in (ggml-vulkan.dll stable-diffusion.dll sdv-ncnn.exe ncnn.dll nsfw\nudenet.ncnn.bin) do if not exist "%~dp0target\vulkan-upstream\bin\%%F" goto prepare
goto launch
:prepare
>&2 echo [sdfx] Preparing the Vulkan runtime...
call "%~dp0scripts\build.bat" --runtime-only 1>&2
if errorlevel 1 exit /b 1

:launch
set "SDFX_NATIVE_ACCESS="
if %SDFX_MAJORN% GEQ 22 set "SDFX_NATIVE_ACCESS=--enable-native-access=ALL-UNNAMED"

if defined SDFX_MCP (
  "%SDFX_JAVA%" -Xlog:disable -Xlog:all=warning:stderr -Djava.awt.headless=true -Dfile.encoding=UTF-8 -Xmx2g -Dsdfx.home="%~dp0." -cp "%SDFX_JAR%" sdfx.mcp.McpMain %*
) else (
  "%SDFX_JAVA%" %SDFX_NATIVE_ACCESS% -Dprism.allowhidpi=true -Dfile.encoding=UTF-8 -Xmx2g -Dsdfx.home="%~dp0." -jar "%SDFX_JAR%" %*
)
exit /b %ERRORLEVEL%
