cmake_minimum_required(VERSION 3.24)
project(dexinf_dm1 LANGUAGES CXX)
set(LIBTORCH_ROOT "" CACHE PATH "Root containing include/ATen and lib/libtorch_cpu.so")
set(NVIDIA_ROOT "${LIBTORCH_ROOT}/../nvidia" CACHE PATH "NVIDIA CUDA 12 and NCCL packages")
set(CMAKE_CUDA_ARCHITECTURES "89;90;120" CACHE STRING "Supported GPU architectures")
enable_language(CUDA)

# Linking libcudart.so.12 alone does not constrain the embedded CUDA images.
option(DEXINF_DM1_CUDA_128 "Build DM1 for CUDA 12.8 drivers" ON)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(prefill_env)
if(DEXINF_DM1_CUDA_128)
    if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR
       NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^12[.]8[.]")
        message(FATAL_ERROR
            "DM1 release builds require CUDA 12.8. Select nvcc with "
            "-DCMAKE_CUDA_COMPILER=/path/to/cuda-12.8/bin/nvcc in a clean build directory. "
            "For local builds targeting a different driver, use -DDEXINF_DM1_CUDA_128=OFF.")
    endif()
    get_filename_component(cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    set(ptxas "${cuda_bin}/ptxas")
    execute_process(COMMAND "${ptxas}" --version OUTPUT_VARIABLE ptxas_version
                    COMMAND_ERROR_IS_FATAL ANY)
    if(NOT ptxas_version MATCHES "release 12[.]8,")
        message(FATAL_ERROR "Expected CUDA 12.8 ptxas at ${ptxas}")
    endif()
    # Triton otherwise selects its own bundled assembler for each architecture.
    set(prefill_env "${CMAKE_COMMAND}" -E env
        "TRITON_PTXAS_PATH=${ptxas}" "TRITON_PTXAS_BLACKWELL_PATH=${ptxas}")
endif()
find_package(Threads REQUIRED)
find_library(CUDA_DRIVER_LIBRARY cuda HINTS "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/lib64/stubs" REQUIRED)
add_custom_command(
    OUTPUT dm1_prefill.inc
    COMMAND ${prefill_env} "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/compile_prefill.py"
        dm1_prefill.inc ${CMAKE_CUDA_ARCHITECTURES}
    DEPENDS compile_prefill.py "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt"
    VERBATIM)

find_path(NLOHMANN_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
find_path(NCCL_INCLUDE_DIR nccl.h HINTS "${NVIDIA_ROOT}/nccl/include" REQUIRED)
find_library(NCCL_LIBRARY NAMES libnccl.so.2 nccl HINTS "${NVIDIA_ROOT}/nccl/lib" REQUIRED)
find_library(CUDART_LIBRARY NAMES libcudart.so.12 HINTS "${NVIDIA_ROOT}/cuda_runtime/lib"
             "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/lib64" REQUIRED)
add_library(dexinf_dm1 SHARED runtime.cc weights.cc vision.cc vlm.cc expert.cc
    vlm_kernels.cu commit.cu collectives.cu prefill.cc dm1_prefill.inc)
target_include_directories(dexinf_dm1 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(dexinf_dm1 PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(dexinf_dm1 SYSTEM PRIVATE
    "${LIBTORCH_ROOT}/include" "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
    "${NCCL_INCLUDE_DIR}" "${NLOHMANN_INCLUDE_DIR}" ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_options(dexinf_dm1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
set_target_properties(dexinf_dm1 PROPERTIES CUDA_RUNTIME_LIBRARY None
    BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")
foreach(lib torch_cpu torch_cuda c10 c10_cuda)
    target_link_libraries(dexinf_dm1 PRIVATE "${LIBTORCH_ROOT}/lib/lib${lib}.so")
endforeach()
target_link_libraries(dexinf_dm1 PRIVATE Threads::Threads ${CUDA_DRIVER_LIBRARY} ${NCCL_LIBRARY} ${CUDART_LIBRARY})
target_link_options(dexinf_dm1 PRIVATE "-Wl,--no-undefined")
install(TARGETS dexinf_dm1 LIBRARY DESTINATION runtime/lib)

# The deployed library uses $ORIGIN. Link the test executables against the
# build-host libraries explicitly so they can run before installation.
function(dm1_test_libraries target)
    target_link_libraries(${target} PRIVATE dexinf_dm1 Threads::Threads
        "-Wl,--push-state,--no-as-needed"
        "${LIBTORCH_ROOT}/lib/libtorch_cpu.so" "${LIBTORCH_ROOT}/lib/libc10.so"
        "${LIBTORCH_ROOT}/lib/libtorch_cuda.so"
        "${LIBTORCH_ROOT}/lib/libc10_cuda.so" ${CUDART_LIBRARY} ${NCCL_LIBRARY}
        "-Wl,--pop-state")
endfunction()

set(DM1_TEST_CHECKPOINT "" CACHE FILEPATH "Optional model.safetensors for the CUDA decode test")
option(DM1_TEST_CPU "Test DM1 history and draft policies without a checkpoint" OFF)
if(DM1_TEST_CPU OR DM1_TEST_CHECKPOINT)
    enable_testing()
    add_executable(dm1_drafter_test tests/drafter.cc)
    target_compile_features(dm1_drafter_test PRIVATE cxx_std_17)
    target_include_directories(dm1_drafter_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dm1_drafter COMMAND dm1_drafter_test)
    add_executable(dm1_vision_test tests/vision.cc)
    target_compile_features(dm1_vision_test PRIVATE cxx_std_17)
    target_include_directories(dm1_vision_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LIBTORCH_ROOT}/include" "${LIBTORCH_ROOT}/include/torch/csrc/api/include")
    dm1_test_libraries(dm1_vision_test)
    add_test(NAME dm1_vision COMMAND dm1_vision_test)
endif()
if(DM1_TEST_CHECKPOINT)
    add_executable(dm1_decode_test tests/decode.cc)
    target_compile_features(dm1_decode_test PRIVATE cxx_std_17)
    target_include_directories(dm1_decode_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LIBTORCH_ROOT}/include" "${LIBTORCH_ROOT}/include/torch/csrc/api/include")
    dm1_test_libraries(dm1_decode_test)
    add_test(NAME dm1_decode COMMAND dm1_decode_test "${DM1_TEST_CHECKPOINT}")
    set_tests_properties(dm1_decode PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
endif()

option(DM1_TEST_TP2 "Test mapped exchange on two visible RTX 4090 GPUs" OFF)
option(DM1_TEST_TP "Test TP2/4/8 graph collectives on visible GPUs" OFF)
if(DM1_TEST_TP2 OR DM1_TEST_TP)
    enable_testing()
    add_executable(dm1_exchange_test tests/exchange.cc)
    target_compile_features(dm1_exchange_test PRIVATE cxx_std_17)
    target_include_directories(dm1_exchange_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${LIBTORCH_ROOT}/include" "${LIBTORCH_ROOT}/include/torch/csrc/api/include"
        "${NCCL_INCLUDE_DIR}" ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    dm1_test_libraries(dm1_exchange_test)
    if(DM1_TEST_TP2)
        add_test(NAME dm1_exchange COMMAND dm1_exchange_test)
        set_tests_properties(dm1_exchange PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90 RUN_SERIAL TRUE)
    endif()
    if(DM1_TEST_TP)
        foreach(size 2 4 8)
            add_test(NAME dm1_tp${size}_graph COMMAND dm1_exchange_test ${size})
            set_tests_properties(dm1_tp${size}_graph PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90 RUN_SERIAL TRUE)
        endforeach()
    endif()
    add_executable(dm1_rank_gate_test tests/rank_gate.cc)
    target_compile_features(dm1_rank_gate_test PRIVATE cxx_std_17)
    target_include_directories(dm1_rank_gate_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(dm1_rank_gate_test PRIVATE Threads::Threads)
    add_test(NAME dm1_rank_gate COMMAND dm1_rank_gate_test)
    set_tests_properties(dm1_rank_gate PROPERTIES TIMEOUT 10)
endif()
