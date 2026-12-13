cmake_minimum_required(VERSION 3.24)
project(prir-projekt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)   # performance is measured only in optimized builds
endif()

option(PIPELINE_WITH_OPENMP "OpenMP engine" ON)
option(PIPELINE_WITH_MPI    "MPI engine"    OFF)
option(PIPELINE_WITH_CUDA   "CUDA engine"   OFF)
option(PIPELINE_WITH_VIDEO  "Video support via the FFmpeg libraries" ON)
option(PIPELINE_WITH_LIFETIME_ANALYSIS "Enable Clang lifetime safety warnings for project C++ sources" OFF)

if(PIPELINE_WITH_LIFETIME_ANALYSIS)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-Wlifetime-safety-permissive" PIPELINE_HAS_LIFETIME_ANALYSIS)
  if(NOT PIPELINE_HAS_LIFETIME_ANALYSIS)
    message(FATAL_ERROR
      "PIPELINE_WITH_LIFETIME_ANALYSIS requires a Clang compiler supporting -Wlifetime-safety-permissive.")
  endif()
endif()

# Every part of the project adds its source files to the targets below.
add_library(pipeline_core STATIC
  src/common/weights.cpp
  src/common/pgm.cpp
  src/common/frame_source.cpp
  src/common/overlay.cpp
  src/common/measure.cpp
  src/seq/engine_seq.cpp)
target_include_directories(pipeline_core PUBLIC include)

if(PIPELINE_WITH_VIDEO)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libswscale libavutil)
  target_sources(pipeline_core PRIVATE src/common/video.cpp)
  target_compile_definitions(pipeline_core PUBLIC PIPELINE_HAVE_VIDEO)
  target_link_libraries(pipeline_core PUBLIC PkgConfig::FFMPEG)
endif()

add_executable(pipeline src/common/main.cpp)
target_link_libraries(pipeline PRIVATE pipeline_core)

if(PIPELINE_WITH_OPENMP)
  find_package(OpenMP REQUIRED)
  target_sources(pipeline PRIVATE src/omp/engine_omp.cpp)
  target_compile_definitions(pipeline PRIVATE PIPELINE_HAVE_OPENMP)
  target_link_libraries(pipeline PRIVATE OpenMP::OpenMP_CXX)
endif()

if(PIPELINE_WITH_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  add_executable(pipeline_mpi src/mpi/main_mpi.cpp)
  target_link_libraries(pipeline_mpi PRIVATE pipeline_core MPI::MPI_CXX)
endif()

if(PIPELINE_WITH_CUDA)
  enable_language(CUDA)
  # Use C++23 for CUDA when the toolkit and CMake know it, otherwise C++20.
  if("cuda_std_23" IN_LIST CMAKE_CUDA_COMPILE_FEATURES)
    set(CMAKE_CUDA_STANDARD 23)
  else()
    set(CMAKE_CUDA_STANDARD 20)
  endif()
  message(STATUS "CUDA C++ standard: ${CMAKE_CUDA_STANDARD}")
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # pipeline was created before enabling the optional CUDA language.
  set_target_properties(pipeline PROPERTIES
    CUDA_STANDARD ${CMAKE_CUDA_STANDARD} CUDA_STANDARD_REQUIRED ON)
  set(PIPELINE_CUDA_ARCH native CACHE STRING "GPU architecture, e.g. 90")
  target_sources(pipeline PRIVATE src/cuda/engine_cuda.cu)
  target_compile_definitions(pipeline PRIVATE PIPELINE_HAVE_CUDA)
  set_target_properties(pipeline PROPERTIES CUDA_ARCHITECTURES ${PIPELINE_CUDA_ARCH})
  add_executable(pipeline_cuda src/cuda/main_cuda.cu)
  set_target_properties(pipeline_cuda PROPERTIES CUDA_ARCHITECTURES ${PIPELINE_CUDA_ARCH})
  target_link_libraries(pipeline_cuda PRIVATE pipeline_core)
endif()

option(PIPELINE_WITH_LIVE "Live camera prototype, needs OpenCV" OFF)

if(PIPELINE_WITH_LIVE)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui)
  find_package(Threads REQUIRED)
  add_executable(pipeline_live src/live/main_live.cpp)
  target_include_directories(pipeline_live PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(pipeline_live PRIVATE pipeline_core ${OpenCV_LIBS} Threads::Threads)
  if(PIPELINE_WITH_OPENMP)
    target_sources(pipeline_live PRIVATE src/omp/engine_omp.cpp)
    target_compile_definitions(pipeline_live PRIVATE PIPELINE_HAVE_OPENMP)
    target_link_libraries(pipeline_live PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(PIPELINE_WITH_CUDA)
    target_sources(pipeline_live PRIVATE src/cuda/engine_cuda.cu)
    target_include_directories(pipeline_live PRIVATE src/cuda)
    target_compile_definitions(pipeline_live PRIVATE PIPELINE_HAVE_CUDA)
    set_target_properties(pipeline_live PROPERTIES CUDA_ARCHITECTURES ${PIPELINE_CUDA_ARCH})
  endif()
endif()

include(CTest)
if(BUILD_TESTING)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)

  add_executable(pipeline_tests
    tests/test_pgm.cpp
    tests/test_weights.cpp
    tests/test_border.cpp
    tests/test_filters.cpp
    tests/test_pipeline.cpp
    tests/test_overlay.cpp
    tests/test_conformance.cpp
    tests/test_frame_range.cpp)
  target_link_libraries(pipeline_tests PRIVATE pipeline_core GTest::gtest_main)
  if(PIPELINE_WITH_OPENMP)
    target_sources(pipeline_tests PRIVATE src/omp/engine_omp.cpp)
    target_compile_definitions(pipeline_tests PRIVATE PIPELINE_HAVE_OPENMP)
    target_link_libraries(pipeline_tests PRIVATE OpenMP::OpenMP_CXX)
  endif()
  gtest_discover_tests(pipeline_tests NO_PRETTY_VALUES)

  if(PIPELINE_WITH_MPI)
    add_executable(test_mpi tests/test_mpi.cpp)
    target_link_libraries(test_mpi PRIVATE pipeline_core MPI::MPI_CXX GTest::gtest)
    add_test(NAME mpi_4_procs
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:test_mpi>)
  endif()

  if(PIPELINE_WITH_CUDA)
    add_executable(test_cuda tests/test_cuda.cpp src/cuda/engine_cuda.cu)
    target_include_directories(test_cuda PRIVATE src/cuda)
    target_link_libraries(test_cuda PRIVATE pipeline_core GTest::gtest_main)
    set_target_properties(test_cuda PROPERTIES CUDA_ARCHITECTURES ${PIPELINE_CUDA_ARCH})
    gtest_discover_tests(test_cuda NO_PRETTY_VALUES)
  endif()
endif()

if(PIPELINE_WITH_LIFETIME_ANALYSIS)
  # Only project targets in this directory. Dependencies such as GoogleTest have their own directory.
  get_property(pipeline_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS pipeline_targets)
    # CTest also creates dashboard targets that have no sources to compile.
    get_target_property(target_type ${target} TYPE)
    if(target_type STREQUAL "UTILITY" OR target_type STREQUAL "INTERFACE_LIBRARY")
      continue()
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wlifetime-safety-permissive>")
  endforeach()
endif()
