cmake_minimum_required(VERSION 3.24)
project(writein_modem LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

option(WRITEIN_COLAB_FATBIN "Build fatbin for T4/A100/3080Ti/L4/H100 (75;80;86;89;90)" OFF)
option(WRITEIN_PTXAS_VERBOSE "Emit ptxas register, local-spill, and shared-memory diagnostics" OFF)
option(WRITEIN_ENABLE_NVTX "Enable NVTX3 profiling markers for Nsight Systems" OFF)
set(WRITEIN_N_NEURONS "16384" CACHE STRING "Number of V1 AdEx neurons (multiple of 1024; default 16384, Colab Pro 49152)")

# Portable CUDA architectures: default to native GPU, or multi-arch Colab fatbin if requested
if(WRITEIN_COLAB_FATBIN)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# Base CUDA flags (--use_fast_math is applied only to plant/stage1/stage2,
# never to safety-critical src/stage3_cbf.cu or src/pipeline_graph.cu, which compile with strict IEEE-754)
set(WRITEIN_CUDA_FLAGS
    --expt-relaxed-constexpr
    -lineinfo
    -allow-unsupported-compiler
)
if(WRITEIN_PTXAS_VERBOSE)
    list(APPEND WRITEIN_CUDA_FLAGS -Xptxas=-v)
endif()
if(MSVC)
    list(APPEND WRITEIN_CUDA_FLAGS
        $<$<NOT:$<CONFIG:Debug>>:-Xcompiler=/O2>
        -Xcompiler=/EHsc
        -Xcompiler=/W3
        -Xcompiler=/D_USE_MATH_DEFINES
        -Xcompiler=/DNOMINMAX
    )
else()
    list(APPEND WRITEIN_CUDA_FLAGS
        -O3
        -Xcompiler=-O3,-Wall,-Wextra,-Wno-unused-parameter
    )
endif()

set(WRITEIN_CXX_FLAGS "")
if(MSVC)
    list(APPEND WRITEIN_CXX_FLAGS
        $<$<NOT:$<CONFIG:Debug>>:/O2>
        /EHsc
        /W3
        /DNOMINMAX
        /D_USE_MATH_DEFINES
    )
else()
    list(APPEND WRITEIN_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter)
endif()

# Fast-math on plant/stage1/stage2; strict IEEE-754 on Stage 3 safety filter and pipeline rollback gate
set_source_files_properties(
    src/plant_adex.cu
    src/stage1_demix.cu
    src/stage2_mpc.cu
    PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
)
set_source_files_properties(
    src/stage3_cbf.cu
    src/pipeline_graph.cu
    PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=false;--prec-div=true;--prec-sqrt=true;--fmad=true>"
)

# Core GPU library (shared library for Python/Colab ctypes + linked by C++ apps/tests)
add_library(writein_core SHARED
    src/plant_adex.cu
    src/stage1_demix.cu
    src/stage2_mpc.cu
    src/stage3_cbf.cu
    src/pipeline_graph.cu
    src/c_api.cpp
)
target_include_directories(writein_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(writein_core
    PRIVATE WRITEIN_BUILD_DLL
    PUBLIC  WRITEIN_N_NEURONS_OVERRIDE=${WRITEIN_N_NEURONS}
)
if(WRITEIN_ENABLE_NVTX)
    target_compile_definitions(writein_core PRIVATE WRITEIN_ENABLE_NVTX=1)
    if(UNIX)
        target_link_libraries(writein_core PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()
target_compile_options(writein_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${WRITEIN_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${WRITEIN_CXX_FLAGS}>
)
target_link_libraries(writein_core PRIVATE CUDA::cudart)
set_target_properties(writein_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
)
if(WIN32)
    target_link_libraries(writein_core PRIVATE winmm)
endif()

# Closed-loop 100k-tick latency benchmark and hardware-portability profiler
add_executable(bench_rt apps/bench_rt.cpp)
target_link_libraries(bench_rt PRIVATE writein_core)
target_compile_options(bench_rt PRIVATE ${WRITEIN_CXX_FLAGS})
if(WIN32)
    target_link_libraries(bench_rt PRIVATE winmm)
endif()

# Stage-1 causal demixer dataset replay binary
add_executable(replay_real apps/replay_real.cpp)
target_link_libraries(replay_real PRIVATE writein_core)
target_compile_options(replay_real PRIVATE ${WRITEIN_CXX_FLAGS})

# Automated unit tests
enable_testing()

add_executable(test_cbf_qp tests/test_cbf_qp.cu)
target_link_libraries(test_cbf_qp PRIVATE writein_core CUDA::cudart)
target_compile_options(test_cbf_qp PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${WRITEIN_CUDA_FLAGS};--ftz=false;--prec-div=true;--prec-sqrt=true>
    $<$<COMPILE_LANGUAGE:CXX>:${WRITEIN_CXX_FLAGS}>
)
add_test(NAME test_cbf_qp COMMAND test_cbf_qp)

add_executable(test_electrochem tests/test_electrochem.cpp)
target_link_libraries(test_electrochem PRIVATE writein_core)
target_compile_options(test_electrochem PRIVATE ${WRITEIN_CXX_FLAGS})
add_test(NAME test_electrochem COMMAND test_electrochem)

add_executable(test_plant_seizure tests/test_plant_seizure.cpp)
target_link_libraries(test_plant_seizure PRIVATE writein_core)
target_compile_options(test_plant_seizure PRIVATE ${WRITEIN_CXX_FLAGS})
add_test(NAME test_plant_seizure COMMAND test_plant_seizure)

add_executable(test_stage1_causality tests/test_stage1_causality.cpp)
target_link_libraries(test_stage1_causality PRIVATE writein_core)
target_compile_options(test_stage1_causality PRIVATE ${WRITEIN_CXX_FLAGS})
add_test(NAME test_stage1_causality COMMAND test_stage1_causality)
