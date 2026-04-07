cmake_minimum_required(VERSION 3.16)
project(mot_tracker VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build type defaults to Release
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CXX_FLAGS_DEBUG "-g -fsanitize=address,undefined")

# ── Dependencies ──────────────────────────────────────────────────────────────
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

# ONNX Runtime — set ONNXRUNTIME_ROOT if not in a standard path
# e.g. cmake .. -DONNXRUNTIME_ROOT=/usr/local
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime installation")
if(ONNXRUNTIME_ROOT)
  set(ONNXRUNTIME_INCLUDE_DIRS ${ONNXRUNTIME_ROOT}/include)
  find_library(ONNXRUNTIME_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib)
else()
  find_path(ONNXRUNTIME_INCLUDE_DIRS onnxruntime_cxx_api.h
    PATHS /usr/local/include /usr/include)
  find_library(ONNXRUNTIME_LIB onnxruntime
    PATHS /usr/local/lib /usr/lib)
endif()

if(NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR "ONNX Runtime not found. Set -DONNXRUNTIME_ROOT=<path>")
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "Eigen3 version: ${EIGEN3_VERSION_STRING}")
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIB}")

# ── Library target (core logic — reusable in tests) ───────────────────────────
add_library(mot_core
  src/Detector.cpp
  src/KalmanTrack.cpp
  src/Hungarian.cpp
  src/Tracker.cpp
)

target_include_directories(mot_core PUBLIC
  include
  ${OpenCV_INCLUDE_DIRS}
  ${ONNXRUNTIME_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

target_link_libraries(mot_core PUBLIC
  ${OpenCV_LIBS}
  ${ONNXRUNTIME_LIB}
  Eigen3::Eigen
)

# ── Main executable ───────────────────────────────────────────────────────────
add_executable(mot_tracker src/main.cpp)
target_link_libraries(mot_tracker PRIVATE mot_core)

# ── Tests (optional — enable with -DBUILD_TESTS=ON) ──────────────────────────
option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
  enable_testing()
  find_package(Catch2 3 QUIET)
  if(Catch2_FOUND)
    add_executable(mot_tests
      tests/test_kalman.cpp
      tests/test_hungarian.cpp
      tests/test_iou.cpp
    )
    target_link_libraries(mot_tests PRIVATE mot_core Catch2::Catch2WithMain)
    add_test(NAME mot_tests COMMAND mot_tests)
  else()
    message(WARNING "Catch2 not found — tests skipped. Install with: apt install catch2")
  endif()
endif()
