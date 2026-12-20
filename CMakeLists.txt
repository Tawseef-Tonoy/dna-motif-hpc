cmake_minimum_required(VERSION 3.18)
project(dna_motif_hpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to Release build for accurate HPC timings
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

# Find OpenMP for multithreaded CPU scanning
find_package(OpenMP REQUIRED)

# Optional CUDA support (enabled automatically on machines with nvcc)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA found (${CMAKE_CUDA_COMPILER}) — GPU & hybrid targets enabled")
else()
    message(STATUS "CUDA not found — building CPU targets only")
endif()

# Shared header-only / common library
add_library(motif_common INTERFACE)
target_include_directories(motif_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src/common)

# Phase 1: Sequential reference scanner (Step 3)
add_executable(scan_seq src/cpu/scan_seq.cpp)
target_link_libraries(scan_seq PRIVATE motif_common)

# Phase 2+: OpenMP CPU scanner (Step 4 — uncomment when implemented)
# add_executable(scan_omp src/cpu/scan_omp.cpp)
# target_link_libraries(scan_omp PRIVATE motif_common OpenMP::OpenMP_CXX)

# Phase 2+ & 3: CUDA and Hybrid targets (enabled automatically on GPU machines)
if(CMAKE_CUDA_COMPILER)
    # add_executable(scan_gpu src/gpu/scan_gpu.cu)
    # target_link_libraries(scan_gpu PRIVATE motif_common)
endif()
