cmake_minimum_required(VERSION 3.21)
project(colmap_headless_integration LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(DEFINED COLMAP_SOURCE)
  # The controller owns this probe; the selected source remains unmodified.
  add_subdirectory("${COLMAP_SOURCE}" colmap)
  set(colmap_target colmap)
elseif(DEFINED COLMAP_SDK)
  set(CMAKE_FIND_USE_PACKAGE_REGISTRY FALSE)
  set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY FALSE)
  find_package(colmap CONFIG REQUIRED
    PATHS "${COLMAP_SDK}/share/colmap" NO_DEFAULT_PATH)
  set(colmap_target colmap::colmap)
else()
  message(FATAL_ERROR "Pass COLMAP_SOURCE or the relocated COLMAP_SDK")
endif()

add_executable(headless_probe consumer.cc)
target_link_libraries(headless_probe PRIVATE ${colmap_target} onnxruntime::onnxruntime)
if(DEFINED COLMAP_SOURCE)
  target_include_directories(headless_probe PRIVATE "${COLMAP_SOURCE}/src")
endif()
