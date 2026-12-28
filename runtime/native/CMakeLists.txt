cmake_minimum_required(VERSION 3.22)
project(dexinf_native LANGUAGES C CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(DM05_BUILD_TESTS "Build native smoke tests" ON)
option(DEXINF_NATIVE_CONTRACT_TESTS
  "Build CPU-only native contract tests against fake CUDA libraries" OFF)
if(DEXINF_NATIVE_CONTRACT_TESTS)
  enable_testing()
endif()
if(DM05_ENABLE_CUBLASLT OR DM05_ENABLE_FASTINFER_RUNTIME OR
   DEXINF_NATIVE_CONTRACT_TESTS)
  add_subdirectory(common/cuda)
endif()
add_subdirectory(dm05)
