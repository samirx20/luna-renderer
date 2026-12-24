@echo off
REM Build rostrum_rt.dll (Rust Vulkan 1.3 + Slang), luna_kernels.exe (compiles its kernels) and hdRostrumRT.dll (thin C++ Hydra delegate) into .build\install
setlocal
set HERE=%~dp0
if "%ROSTRUM3D_SDK%"=="" (set SDK=%USERPROFILE%\.rostrum\libs\3d\current\sdk) else (set SDK=%ROSTRUM3D_SDK%)
if not exist "%SDK%\usd\include\pxr\pxr.h" (echo build.bat: no OpenUSD in "%SDK%" ^(set ROSTRUM3D_SDK^) & exit /b 1)

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

rem (a release checks everything first: the renderer's Rust only, and nothing is built or installed)
if "%ROSTRUM_CONFIGURE_ONLY%"=="1" (
  pushd "%HERE%engine"
  cargo check --release --lib --bin luna_kernels || (popd & exit /b 1)
  popd
  exit /b 0
)

pushd "%HERE%engine"
cargo build --release --lib --bin luna_kernels || (popd & exit /b 1)
popd

set RT_LIB_DIR=%HERE%engine\target\release
if not exist "%RT_LIB_DIR%\rostrum_rt.dll.lib" (
  for %%I in ("%HERE%..\..\..") do set RT_LIB_DIR=%%~fI\target\release
)
if not exist "%RT_LIB_DIR%\rostrum_rt.dll.lib" (
  echo build.bat: rostrum_rt.dll.lib not found in "%RT_LIB_DIR%"
  exit /b 1
)

cmake -S "%HERE%." -B "%HERE%.build\obj" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSDK="%SDK%" -DRT_LIB_DIR="%RT_LIB_DIR%" -DCMAKE_INSTALL_PREFIX="%HERE%.build\install" || exit /b 1
cmake --build "%HERE%.build\obj" -j 4 || exit /b 1
cmake --install "%HERE%.build\obj" || exit /b 1
