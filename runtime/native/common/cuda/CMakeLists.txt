# Model-neutral CUDA primitives. Each OBJECT library is archived into exactly
# one existing consumer library (dm05_runtime, dm05_cublaslt), so downstream
# static link lists stay unchanged. Consumers link the real CUDA libraries;
# these targets carry headers only, which lets contract tests use fakes.
find_package(CUDAToolkit REQUIRED)

add_library(dexinf_cuda_context OBJECT src/context.cpp)
add_library(dexinf_cuda_cublaslt OBJECT
  src/cublaslt_handle.cpp
  src/scaled_gemm.cpp)
foreach(target IN ITEMS dexinf_cuda_context dexinf_cuda_cublaslt)
  target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(${target} SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endforeach()

if(DEXINF_NATIVE_CONTRACT_TESTS)
  add_executable(dexinf_cuda_scaled_gemm_contract_test
    tests/scaled_gemm_contract_test.cpp)
  target_link_libraries(dexinf_cuda_scaled_gemm_contract_test PRIVATE
    dexinf_cuda_cublaslt)
  target_compile_options(dexinf_cuda_scaled_gemm_contract_test PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME dexinf_cuda_scaled_gemm_contract
    COMMAND dexinf_cuda_scaled_gemm_contract_test)
endif()
