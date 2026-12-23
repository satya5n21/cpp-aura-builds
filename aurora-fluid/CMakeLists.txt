cmake_minimum_required(VERSION 3.24)
project(aurora_fluid LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- Dependencies -----------------------------------------------------------
# Prefer the official prebuilt raylib in third_party/ (MinGW), otherwise
# build it from source with FetchContent.
set(RAYLIB_PREBUILT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/raylib-5.5_win64_mingw-w64")
if(MINGW AND EXISTS "${RAYLIB_PREBUILT_DIR}/lib/libraylib.a")
  message(STATUS "Using prebuilt raylib: ${RAYLIB_PREBUILT_DIR}")
  add_library(raylib STATIC IMPORTED)
  set_target_properties(raylib PROPERTIES
    IMPORTED_LOCATION "${RAYLIB_PREBUILT_DIR}/lib/libraylib.a"
    INTERFACE_INCLUDE_DIRECTORIES "${RAYLIB_PREBUILT_DIR}/include"
    INTERFACE_LINK_LIBRARIES "opengl32;gdi32;winmm")
else()
  include(FetchContent)
  set(FETCHCONTENT_QUIET OFF)
  set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    raylib
    URL https://github.com/raysan5/raylib/archive/refs/tags/5.5.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(raylib)
endif()

# ---- Aurora -----------------------------------------------------------------
add_executable(aurora
  src/main.cpp
  src/fluid.cpp
  src/particles.cpp)

target_include_directories(aurora PRIVATE src)
target_link_libraries(aurora PRIVATE raylib)

if(MSVC)
  target_compile_options(aurora PRIVATE /W4 /permissive- $<$<CONFIG:Release>:/O2 /fp:fast /arch:AVX2>)
else()
  target_compile_options(aurora PRIVATE -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native -ffast-math>)
endif()

if(MINGW)
  # Self-contained exe: no libstdc++/libgcc DLLs needed next to it.
  target_link_options(aurora PRIVATE -static)
  # Win64 only guarantees 16-byte stack alignment, but GCC's AVX code may
  # spill with 32-byte aligned moves (GCC bug 54412) -> random segfaults
  # with -march=native. Make the assembler emit unaligned moves instead.
  target_compile_options(aurora PRIVATE -Wa,-muse-unaligned-vector-move)
endif()
