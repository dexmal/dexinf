add_library(dm05_weight_pack STATIC src/dm05_weight_pack.cpp)
target_include_directories(dm05_weight_pack PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(dm05_weight_pack PUBLIC cxx_std_20)
target_compile_options(dm05_weight_pack PRIVATE -Wall -Wextra -Wpedantic -Werror)

if(DM05_BUILD_TESTS)
  add_executable(dm05_weight_pack_smoke tests/weight_pack_smoke.cpp)
  target_link_libraries(dm05_weight_pack_smoke PRIVATE dm05_weight_pack)

  add_executable(dm05_weight_pack_format tests/weight_pack_format.cpp)
  target_link_libraries(dm05_weight_pack_format PRIVATE dm05_weight_pack)

  add_executable(dm05_debug_dump_smoke
    tests/debug_dump_smoke.cpp
    src/dm05_debug_dump.cpp)
  target_include_directories(dm05_debug_dump_smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_features(dm05_debug_dump_smoke PRIVATE cxx_std_20)
  target_compile_options(dm05_debug_dump_smoke PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
endif()

option(DM05_ENABLE_CUDA_RUNTIME "Build CUDA runtime utilities" OFF)
if(DM05_ENABLE_CUDA_RUNTIME)
  find_package(CUDAToolkit REQUIRED)
  add_library(dm05_device_weights STATIC src/dm05_device_weights.cpp)
  target_include_directories(dm05_device_weights PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(dm05_device_weights PUBLIC cxx_std_20)
  target_compile_options(dm05_device_weights PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(dm05_device_weights PUBLIC
    dm05_weight_pack CUDA::cudart)

  if(DM05_BUILD_TESTS)
    add_executable(dm05_device_weights_smoke tests/device_weights_smoke.cpp)
    target_link_libraries(dm05_device_weights_smoke PRIVATE
      dm05_device_weights)
  endif()
endif()

option(DM05_ENABLE_TENSORRT "Build the native TensorRT execution layer" OFF)
if(DM05_ENABLE_TENSORRT)
  find_package(CUDAToolkit REQUIRED)
  set(TENSORRT_ROOT "" CACHE PATH "TensorRT source/install root")
  set(TENSORRT_LIBRARY_DIR "" CACHE PATH "Directory containing libnvinfer")
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT}/include REQUIRED)
  find_library(TENSORRT_NVINFER_LIBRARY
    NAMES nvinfer nvinfer.so.10 libnvinfer.so.10
    HINTS ${TENSORRT_LIBRARY_DIR} ${TENSORRT_ROOT}/lib ${TENSORRT_ROOT}/lib64
    REQUIRED)

  add_library(dm05_tensorrt STATIC src/dm05_tensorrt.cpp)
  target_include_directories(dm05_tensorrt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(dm05_tensorrt SYSTEM PUBLIC ${TENSORRT_INCLUDE_DIR})
  target_compile_features(dm05_tensorrt PUBLIC cxx_std_20)
  target_compile_options(dm05_tensorrt PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(dm05_tensorrt PUBLIC CUDA::cudart ${TENSORRT_NVINFER_LIBRARY})

  if(DM05_BUILD_TESTS)
    add_executable(dm05_tensorrt_execute_smoke tests/tensorrt_execute_smoke.cpp)
    target_link_libraries(dm05_tensorrt_execute_smoke PRIVATE dm05_tensorrt)

    add_executable(dm05_tensorrt_context_smoke tests/tensorrt_context_smoke.cpp)
    target_link_libraries(dm05_tensorrt_context_smoke PRIVATE dm05_tensorrt)

    add_executable(dm05_tensorrt_inspect tests/tensorrt_inspect.cpp)
    target_include_directories(dm05_tensorrt_inspect SYSTEM PRIVATE
      ${TENSORRT_INCLUDE_DIR})
    target_compile_features(dm05_tensorrt_inspect PRIVATE cxx_std_20)
    target_link_libraries(dm05_tensorrt_inspect PRIVATE
      ${TENSORRT_NVINFER_LIBRARY} CUDA::cudart)
  endif()
endif()

option(DM05_ENABLE_CUBLASLT "Build the native cuBLASLt GEMM layer" OFF)
if(DM05_ENABLE_CUBLASLT)
  find_package(CUDAToolkit REQUIRED)
  add_library(dm05_cublaslt STATIC src/dm05_cublaslt.cpp)
  target_include_directories(dm05_cublaslt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(dm05_cublaslt PUBLIC cxx_std_20)
  target_compile_options(dm05_cublaslt PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # Common handle/scaled-GEMM objects are archived into dm05_cublaslt.
  target_link_libraries(dm05_cublaslt PUBLIC
    dexinf_cuda_cublaslt CUDA::cudart CUDA::cuda_driver CUDA::cublasLt CUDA::cublas)

  if(DM05_BUILD_TESTS)
    add_executable(dm05_cublaslt_gemm_smoke tests/cublaslt_gemm_smoke.cpp)
    target_link_libraries(dm05_cublaslt_gemm_smoke PRIVATE
      dm05_cublaslt dm05_weight_pack)

    add_executable(dm05_cublaslt_snapflow_modulation_smoke
      tests/cublaslt_snapflow_modulation_smoke.cpp)
    target_link_libraries(dm05_cublaslt_snapflow_modulation_smoke PRIVATE
      dm05_cublaslt dm05_weight_pack)
  endif()
endif()

option(DM05_ENABLE_FASTINFER_RUNTIME "Build the complete DM05 native runtime" OFF)
set(DM05_CUDA_ARCH "89" CACHE STRING "Native GPU architecture: 89 or 110")
option(DM05_ENABLE_THOR_FP8 "Include the optional SM110 quantized execution path" ON)
if(NOT DM05_CUDA_ARCH MATCHES "^(89|110)$")
  message(FATAL_ERROR "DM05_CUDA_ARCH must be 89 or 110")
endif()
if(DM05_ENABLE_FASTINFER_RUNTIME OR DEXINF_NATIVE_CONTRACT_TESTS)
  set(DM05_AOT_ROOT
    ${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/dm05/generated/sm89/dm05_bundle_v1
    CACHE PATH "Generated DM05 AOT bundle")
  set(DM05_FLEX_B704_ROOT
    ${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/dm05/generated/sm89/flex_b704
    CACHE PATH "Generated exact b704 FlexAttention bundle")
  set(DM05_ROBOTWIN_AOT_ROOT
    ${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/dm05/generated/sm89/robotwin2_suffix50
    CACHE PATH "Generated public RoboTwin2 chunk-50 suffix AOT bundle")
  set(DM05_ROBOTWIN_SNAPFLOW_AOT_ROOT
    ${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/dm05/generated/sm89/robotwin2_snapflow50
    CACHE PATH "Generated public RoboTwin2 chunk-50 SnapFlow update AOT")
  file(GLOB DM05_ROBOTWIN_SNAPFLOW_AOT_SOURCES CONFIGURE_DEPENDS ${DM05_ROBOTWIN_SNAPFLOW_AOT_ROOT}/*.c)
  if(NOT DM05_ROBOTWIN_SNAPFLOW_AOT_SOURCES)
    message(FATAL_ERROR "RoboTwin2 SnapFlow AOT missing; run python -m dexinf.build.native_build.snapflow_aot")
  endif()
  file(GLOB DM05_ROBOTWIN_AOT_SOURCES CONFIGURE_DEPENDS ${DM05_ROBOTWIN_AOT_ROOT}/*.c)
  if(NOT DM05_ROBOTWIN_AOT_SOURCES)
    message(FATAL_ERROR "RoboTwin2 suffix AOT assets missing; run python -m dexinf.build.native_build.robotwin_aot")
  endif()
  if(NOT DM05_CUDA_ARCH STREQUAL "89")
    foreach(suffix_root IN ITEMS "${DM05_ROBOTWIN_AOT_ROOT}" "${DM05_ROBOTWIN_SNAPFLOW_AOT_ROOT}")
      if(NOT EXISTS "${suffix_root}/manifest.json")
        message(FATAL_ERROR "RoboTwin suffix AOT needs a target-bound manifest")
      endif()
      file(READ "${suffix_root}/manifest.json" suffix_manifest)
      string(JSON suffix_arch ERROR_VARIABLE suffix_error GET "${suffix_manifest}" compile_target arch)
      if(suffix_error OR NOT "${suffix_arch}" STREQUAL "${DM05_CUDA_ARCH}")
        message(FATAL_ERROR "RoboTwin suffix AOT target mismatch; regenerate on the target GPU")
      endif()
    endforeach()
  endif()
  file(GLOB DM05_AOT_SHARED_SOURCES CONFIGURE_DEPENDS
    ${DM05_AOT_ROOT}/shared/*.c)
  set(DM05_AOT_SOURCES ${DM05_AOT_SHARED_SOURCES}
    ${DM05_ROBOTWIN_AOT_SOURCES}
    ${DM05_ROBOTWIN_SNAPFLOW_AOT_SOURCES})
  if(DM05_CUDA_ARCH STREQUAL "89")
    list(APPEND DM05_AOT_SOURCES
      ${DM05_FLEX_B704_ROOT}/dm05_flex_b704_embedded.c)
  endif()
  set(DM05_AOT_INCLUDE_DIRS
    ${DM05_AOT_ROOT}/shared
    ${DM05_FLEX_B704_ROOT}
    ${DM05_ROBOTWIN_AOT_ROOT}
    ${DM05_ROBOTWIN_SNAPFLOW_AOT_ROOT})
  foreach(bucket IN ITEMS 576 704 768 896 1024)
    file(GLOB bucket_sources CONFIGURE_DEPENDS
      ${DM05_AOT_ROOT}/b${bucket}/*.c)
    list(APPEND DM05_AOT_SOURCES ${bucket_sources})
    list(APPEND DM05_AOT_INCLUDE_DIRS ${DM05_AOT_ROOT}/b${bucket})
  endforeach()
  if(NOT DM05_AOT_SHARED_SOURCES)
    message(FATAL_ERROR "complete SM89 DM05 AOT bundle is missing")
  endif()
  set_source_files_properties(${DM05_AOT_SOURCES}
    PROPERTIES COMPILE_OPTIONS "-w")
endif()

if(DM05_ENABLE_FASTINFER_RUNTIME)
  if(NOT DM05_ENABLE_CUDA_RUNTIME OR NOT DM05_ENABLE_CUBLASLT OR
     NOT DM05_ENABLE_TENSORRT)
    message(FATAL_ERROR
      "DM05_ENABLE_FASTINFER_RUNTIME requires CUDA runtime, cuBLASLt, and TensorRT")
  endif()

  if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
  endif()
  enable_language(CUDA)
  add_library(dm05_prefix_mlp_cuda OBJECT
    ../../kernels/dm05/cuda/dm05_prefix_mlp_bf16.cu
    src/dm05_public_snapflow.cu
    src/dm05_public_transpose.cu
    src/dm05_public_prefix_postnorm.cu
    src/dm05_public_suffix_postnorm.cu
    src/dm05_public_qknorm.cu)
  target_include_directories(dm05_prefix_mlp_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(dm05_prefix_mlp_cuda PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES ${DM05_CUDA_ARCH})
  target_compile_options(dm05_prefix_mlp_cuda PRIVATE --fmad=false)

  # Keep the public oracle's CUTLASS arithmetic separate from the fused
  # kernels' --fmad=false policy. SM86 compilation reproduces the reference on
  # the validated SM89 deployment target.
  add_library(dm05_public_attention_cuda OBJECT src/dm05_public_attention.cu)
  target_include_directories(dm05_public_attention_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(dm05_public_attention_cuda SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/public_attention/include)
  set_target_properties(dm05_public_attention_cuda PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 86)
  target_compile_options(dm05_public_attention_cuda PRIVATE --expt-relaxed-constexpr)

  add_library(dm05_aot_bundle STATIC ${DM05_AOT_SOURCES})
  target_include_directories(dm05_aot_bundle PUBLIC ${DM05_AOT_INCLUDE_DIRS})
  target_link_libraries(dm05_aot_bundle PUBLIC CUDA::cuda_driver)

  add_library(dm05_runtime STATIC
    $<TARGET_OBJECTS:dm05_prefix_mlp_cuda>
    $<TARGET_OBJECTS:dm05_public_attention_cuda>
    src/dm05_debug_dump.cpp
    src/dm05_flex_block_metadata.cpp
    src/dm05_kernels.cpp
    src/dm05_runtime.cpp)
  target_compile_definitions(dm05_runtime PRIVATE DM05_TARGET_SM=${DM05_CUDA_ARCH})
  if(DM05_CUDA_ARCH STREQUAL "89")
    target_sources(dm05_runtime PRIVATE src/dm05_flex_b704_driver.cpp)
  elseif(DM05_ENABLE_THOR_FP8)
    set(DM05_THOR_AOT_ROOT "" CACHE PATH "thorFP8 generated AOT launch table")
    set(FLASHRT_ROOT "" CACHE PATH "FlashRT headers for the retained reference FA2 kernel")
    if(NOT EXISTS "${DM05_THOR_AOT_ROOT}/dm05_thor_aot.h")
      message(FATAL_ERROR "Build thorFP8 AOT kernels and set DM05_THOR_AOT_ROOT")
    endif()
    set(FA2_ROOT ${FLASHRT_ROOT}/csrc/attention/flash_attn_2_src)
    if(NOT EXISTS "${FA2_ROOT}/flash_attn/flash_fwd_kernel.h")
      message(FATAL_ERROR "FLASHRT_ROOT must provide FA2 and CUTLASS headers")
    endif()
    file(GLOB THOR_AOT CONFIGURE_DEPENDS ${DM05_THOR_AOT_ROOT}/*.c)
    set_source_files_properties(${THOR_AOT} PROPERTIES COMPILE_OPTIONS "-w")
    target_sources(dm05_aot_bundle PRIVATE ${THOR_AOT} ${DM05_THOR_AOT_ROOT}/dm05_thor_aot.cpp)
    target_include_directories(dm05_aot_bundle PUBLIC ${DM05_THOR_AOT_ROOT})
    target_sources(dm05_runtime PRIVATE src/dm05_thor_fp8.cpp)
    add_library(dm05_thor_cuda OBJECT
      ../../kernels/dm05/cuda/thor/dm05_prefix_attention_fa2.cu
      ../../kernels/dm05/cuda/thor/dm05_prefix_norm.cu
      ../../kernels/dm05/cuda/thor/dm05_prefix_qknorm_rope.cu
      ../../kernels/dm05/cuda/thor/dm05_suffix_w8a8.cu)
    target_include_directories(dm05_thor_cuda PRIVATE ${FA2_ROOT} ${FA2_ROOT}/cutlass/include)
    set_target_properties(dm05_thor_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES OFF)
    # Norm/RoPE must keep the reference's precise arithmetic. Only the FA2 and
    # quantized suffix translation units opt into fast math.
    set_source_files_properties(
      ../../kernels/dm05/cuda/thor/dm05_prefix_attention_fa2.cu
      ../../kernels/dm05/cuda/thor/dm05_suffix_w8a8.cu
      PROPERTIES COMPILE_OPTIONS --use_fast_math)
    target_compile_options(dm05_thor_cuda PRIVATE -O3
      --expt-relaxed-constexpr -gencode=arch=compute_110a,code=sm_110a)
    target_sources(dm05_runtime PRIVATE $<TARGET_OBJECTS:dm05_thor_cuda>)
    target_compile_definitions(dm05_runtime PRIVATE DM05_ENABLE_THOR_FP8=1)
  endif()
  target_include_directories(dm05_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${DM05_AOT_INCLUDE_DIRS})
  target_include_directories(dm05_runtime SYSTEM PUBLIC ${TENSORRT_INCLUDE_DIR})
  target_compile_features(dm05_runtime PUBLIC cxx_std_20)
  target_compile_options(dm05_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror
    -Wno-deprecated-declarations -Wno-unused-parameter)
  # The common driver-context object is archived into dm05_runtime.
  target_link_libraries(dm05_runtime PUBLIC
    dexinf_cuda_context
    dm05_aot_bundle
    dm05_device_weights
    dm05_cublaslt
    dm05_tensorrt
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublasLt)

  install(TARGETS
    dm05_runtime dm05_aot_bundle dm05_device_weights dm05_cublaslt
    dm05_tensorrt dm05_weight_pack
    ARCHIVE DESTINATION lib)
  install(FILES include/dm05_runtime.h DESTINATION include)

  if(DM05_BUILD_TESTS)
    add_executable(dm05_public_attention_smoke tests/public_attention_smoke.cpp)
    target_link_libraries(dm05_public_attention_smoke PRIVATE dm05_runtime)

    add_executable(dm05_public_projection_smoke tests/public_projection_smoke.cpp)
    target_link_libraries(dm05_public_projection_smoke PRIVATE dm05_runtime)

    add_executable(dm05_runtime_smoke tests/runtime_smoke.cpp)
    target_link_libraries(dm05_runtime_smoke PRIVATE dm05_runtime)

    foreach(test_name IN ITEMS modulation prefix_stack suffix_stack snapflow_kernels)
      add_executable(dm05_${test_name}_smoke tests/${test_name}_smoke.cpp)
      target_link_libraries(dm05_${test_name}_smoke PRIVATE dm05_runtime)
    endforeach()
    target_include_directories(dm05_prefix_stack_smoke PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(dm05_rmsnorm_parity_smoke tests/rmsnorm_parity_smoke.cpp)
    target_link_libraries(dm05_rmsnorm_parity_smoke PRIVATE dm05_runtime)

    add_executable(dm05_rmsnorm_bucket_smoke tests/rmsnorm_bucket_smoke.cpp)
    target_link_libraries(dm05_rmsnorm_bucket_smoke PRIVATE dm05_runtime)

    add_executable(dm05_prefix_attention_parity_smoke
      tests/prefix_attention_parity_smoke.cpp)
    target_include_directories(dm05_prefix_attention_parity_smoke PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(dm05_prefix_attention_parity_smoke PRIVATE
      dm05_runtime)
  endif()
endif()

if(DEXINF_NATIVE_CONTRACT_TESTS)
  # Real generated AOT loaders and DM05 module ownership, linked against a
  # fake driver instead of libcuda; runs without a GPU.
  add_executable(dm05_kernel_context_contract_test
    tests/kernel_context_contract_test.cpp
    src/dm05_kernels.cpp
    src/dm05_flex_b704_driver.cpp
    ${DM05_AOT_SOURCES})
  target_include_directories(dm05_kernel_context_contract_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${DM05_AOT_INCLUDE_DIRS})
  target_compile_definitions(dm05_kernel_context_contract_test PRIVATE
    DM05_TARGET_SM=${DM05_CUDA_ARCH})
  target_link_libraries(dm05_kernel_context_contract_test PRIVATE
    dexinf_cuda_context)
  add_test(NAME dm05_kernel_context_contract
    COMMAND dm05_kernel_context_contract_test)
endif()
