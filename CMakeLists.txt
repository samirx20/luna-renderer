# The Rostrum Fast RT Hydra render delegate (hdRostrumRT): thin C++ Hydra shim over Rust/Vulkan/Slang rostrum_rt.dll
cmake_minimum_required(VERSION 3.20)
project(hdRostrumRT CXX)
set(CMAKE_CXX_STANDARD 17)
set(SDK "" CACHE PATH "the library folder's sdk (usd, tbb, python/313)")
set(RT_LIB_DIR "" CACHE PATH "directory holding rostrum_rt.dll.lib and rostrum_rt.dll")
# The 3D window presents Luna through Qt RHI (Vulkan / Metal, renderPass.cpp _ExecuteRhi) and the engine program
# reads its pictures back: the delegate has no OpenGL header or library at all.
set(_hdrt_need usd/include/pxr/pxr.h usd/lib/usd_ms.lib tbb/lib/tbb.lib python/313/include/Python.h)
foreach(need ${_hdrt_need})
  if(NOT EXISTS "${SDK}/${need}")
    message(FATAL_ERROR "SDK must point at the library folder's sdk: no ${need} in '${SDK}'")
  endif()
endforeach()

if(NOT EXISTS "${RT_LIB_DIR}/rostrum_rt.dll.lib")
  message(FATAL_ERROR "RT_LIB_DIR must contain rostrum_rt.dll.lib (build apps/3d/rt/engine with cargo build --release first)")
endif()

function(hdrt_trim_file_prefix dir)
  if(MSVC AND dir)
    file(TO_NATIVE_PATH "${dir}" _native)
    string(REGEX REPLACE "[\\\\/]+$" "" _native "${_native}")
    add_compile_options("/d1trimfile:${_native}")
  endif()
endfunction()
hdrt_trim_file_prefix("${SDK}")
hdrt_trim_file_prefix("${CMAKE_CURRENT_SOURCE_DIR}")

file(GLOB SRC hydra/*.cpp hydra/*.h)
add_library(hdRostrumRT SHARED ${SRC})
target_include_directories(hdRostrumRT PRIVATE hydra)
target_include_directories(hdRostrumRT SYSTEM PRIVATE ${SDK}/usd/include ${SDK}/tbb/include ${SDK}/python/313/include)
target_compile_definitions(hdRostrumRT PRIVATE NOMINMAX _USE_MATH_DEFINES WIN32_LEAN_AND_MEAN
  __TBB_show_deprecation_message_atomic_H __TBB_show_deprecation_message_task_H)
target_compile_options(hdRostrumRT PRIVATE /EHsc /bigobj /Zc:inline- /utf-8 /W3 /wd4244 /wd4267 /wd4305)
target_link_directories(hdRostrumRT PRIVATE ${SDK}/python/313/libs ${SDK}/tbb/lib ${RT_LIB_DIR})
target_link_libraries(hdRostrumRT PRIVATE
  ${SDK}/usd/lib/usd_ms.lib ${SDK}/tbb/lib/tbb.lib ${RT_LIB_DIR}/rostrum_rt.dll.lib)

install(TARGETS hdRostrumRT RUNTIME DESTINATION .)
install(FILES ${RT_LIB_DIR}/rostrum_rt.dll DESTINATION .)
# compiles Luna's kernels in a process of its own (engine/src/kernel_helper.rs); it loads the DLL from its own folder
install(PROGRAMS ${RT_LIB_DIR}/luna_kernels.exe DESTINATION .)
install(FILES resources/plugInfo.json DESTINATION hdRostrumRT/resources)
install(FILES plugInfo.root.json DESTINATION . RENAME plugInfo.json)
