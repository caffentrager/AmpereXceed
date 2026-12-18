cmake_minimum_required(VERSION 3.24)
project(CUDAXceed VERSION 0.5.1 LANGUAGES CXX)

# Portable CUDA upstream base for Qwen3.8-Flash-Next (qwen4exp).
# Architecture forks (VoltaXceed / AmpereXceed / BlackwellXceed) set -DCX_ARCH_PACK=<pack>.
include(cmake/arch_pack.cmake)
if(DEFINED CX_CUDA_ARCH AND NOT DEFINED VX_CUDA_ARCH)
  set(VX_CUDA_ARCH "${CX_CUDA_ARCH}")
endif()
if(DEFINED CX_NATIVE_ARCH AND NOT VX_NATIVE_ARCH)
  set(VX_NATIVE_ARCH "${CX_NATIVE_ARCH}")
endif()

# CUDAXceed (portable CUDA base; architecture forks: VoltaXceed / AmpereXceed / BlackwellXceed):
# a 3-tier (VRAM / RAM / SSD) offloading inference engine across Pascal through Blackwell (sm_61 to sm_121a).
# Host code is portable C++20 (Linux and Windows); GPU code builds fatbinaries (SASS + PTX) or single-arch native targets.
option(VX_CUDA "Build the CUDA parts (sm_61..sm_121a)" ON)
if(APPLE)
  message(FATAL_ERROR "macOS is not currently supported; CUDAXceed/VoltaXceed targets Linux and Windows.")
endif()
set(VX_KV_MODE "f16" CACHE STRING "KV build variant: f16, f32, k32, i8")
set_property(CACHE VX_KV_MODE PROPERTY STRINGS f16 f32 k32 i8)
if(VX_KV_MODE STREQUAL "f32")
  add_compile_definitions(VX_KV_FP32 VX_K_FP32 VX_V_FP32)
elseif(VX_KV_MODE STREQUAL "k32")
  add_compile_definitions(VX_K_FP32)
elseif(VX_KV_MODE STREQUAL "i8")
  add_compile_definitions(VX_KV_INT8)
elseif(NOT VX_KV_MODE STREQUAL "f16")
  message(FATAL_ERROR "Unknown VX_KV_MODE=${VX_KV_MODE}")
endif()

option(VX_ENABLE_TEST_HOOKS "Enable internal fault-injection environment hooks" OFF)
if(VX_ENABLE_TEST_HOOKS)
  add_compile_definitions(VX_ENABLE_TEST_HOOKS=1)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/.git/HEAD")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/HEAD")
  file(READ "${CMAKE_SOURCE_DIR}/.git/HEAD" _VX_GIT_HEAD_RAW)
  string(STRIP "${_VX_GIT_HEAD_RAW}" _VX_GIT_HEAD_STR)
  if(_VX_GIT_HEAD_STR MATCHES "^ref: (.+)$")
    if(EXISTS "${CMAKE_SOURCE_DIR}/.git/${CMAKE_MATCH_1}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/${CMAKE_MATCH_1}")
    endif()
    if(EXISTS "${CMAKE_SOURCE_DIR}/.git/packed-refs")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/packed-refs")
    endif()
  endif()
endif()
if(NOT VX_GIT_SHA OR VX_GIT_SHA STREQUAL "unknown")
  execute_process(
    COMMAND git describe --always --dirty --abbrev=12
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE VX_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
endif()
if(NOT VX_GIT_SHA)
  set(VX_GIT_SHA "unknown")
endif()
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\"${VX_GIT_SHA}-${VX_KV_MODE}\""
)
if(CX_ARCH_PACK STREQUAL "volta")
  set(CX_BRAND_NAME "VoltaXceed")
  set(CX_BRAND_SLUG "voltaxceed")
elseif(CX_ARCH_PACK STREQUAL "ampere")
  set(CX_BRAND_NAME "AmpereXceed")
  set(CX_BRAND_SLUG "amperexceed")
elseif(CX_ARCH_PACK STREQUAL "blackwell")
  set(CX_BRAND_NAME "BlackwellXceed")
  set(CX_BRAND_SLUG "blackwellxceed")
else()
  set(CX_BRAND_NAME "CUDAXceed")
  set(CX_BRAND_SLUG "cudaxceed")
endif()
set_source_files_properties(
  src/cli/vx_main.cpp
  src/prefill/vx_pf_main.cpp
  src/tier/vx_tier_main.cpp
  src/probe/probe_host.cpp
  src/probe/probe_cuda.cu
  src/serve/notice.cpp
  src/serve/cli.cpp
  src/serve/openai.cpp
  src/serve/ollama.cpp
  src/serve/anthropic.cpp
  src/serve/gpu_backend.cpp
  src/spec/vx_spec_main.cpp
  src/spec/vx_spec_gpu.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"${CX_BRAND_NAME}\";CX_BRAND_SLUG=\"${CX_BRAND_SLUG}\""
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Lower compiler bounds are required for C++20 (<format>); CUDA host-compiler upper bounds
# are checked when VX_CUDA=ON according to the detected CUDA toolkit version.
set(_VX_CUDA12_COMPILER_HINT "Pass -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 (Linux) or -T v143 (Visual Studio 2022) when building with CUDA 12.x, or upgrade to CUDA 13.x+ (for sm_75+ GPUs)")
set(_VX_CUDA13_COMPILER_HINT "Pass -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15 (Linux, GCC 13-15 / Clang 17-20) or -T v143 (Visual Studio 2022) when building with CUDA 13.0-13.1, or upgrade to CUDA 13.2+")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
    message(FATAL_ERROR "${CX_BRAND_NAME} needs GCC >= 13 for C++20 <format> (found ${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
    message(FATAL_ERROR "${CX_BRAND_NAME} needs Clang >= 17 for C++20 <format> (found ${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(MSVC)
  if(MSVC_VERSION LESS 1930)
    message(FATAL_ERROR "${CX_BRAND_NAME} needs MSVC >= 1930 (Visual Studio 2022+) for C++20 <format> (found ${MSVC_VERSION})")
  endif()
else()
  message(FATAL_ERROR "${CX_BRAND_NAME} supports GCC, Clang and MSVC only (found ${CMAKE_CXX_COMPILER_ID})")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VX_WERROR "Treat compiler warnings as errors" OFF)
if(MSVC)
  add_compile_options(
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,vxserve_tp>>>:/W4>"
    "$<$<COMPILE_LANGUAGE:CXX>:/permissive-;/utf-8;/EHsc;/bigobj>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc,/permissive-,/bigobj,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
  )
  if(VX_WERROR)
    add_compile_options("$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,vxserve_tp>>>:/WX>")
  endif()
  # MSVC 19.44+ backend emits C4702 inside third_party/minja/minja.hpp template instantiations despite /external:W0.
  set_source_files_properties(
    src/serve/chat_template.cpp
    tests/close_fixture.cpp
    PROPERTIES COMPILE_OPTIONS "/wd4702"
  )
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,vxserve_tp>>>:-Wall;-Wextra;-Wno-unused-parameter>"
    "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>"
  )
  if(VX_WERROR)
    add_compile_options(
      "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,vxserve_tp>>>:-Werror>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcompiler=-Werror>"
    )
  endif()
endif()

option(VX_NATIVE_ARCH "Compile CUDA kernels only for the locally detected GPU (fast developer build)" OFF)
option(VX_ALLOW_UNSUPPORTED_COMPILER "Downgrade CUDA host compiler ceiling checks to warnings" OFF)
if(VX_ALLOW_UNSUPPORTED_COMPILER)
  set(_VX_COMP_CHECK_LEVEL WARNING)
else()
  set(_VX_COMP_CHECK_LEVEL FATAL_ERROR)
endif()
if(VX_CUDA)
  # Probe nvcc version and supported sm_XX targets before enable_language(CUDA) so CMAKE_CUDA_ARCHITECTURES
  # never feeds dropped targets (such as sm_61/sm_70 on CUDA 13.x+) into CMake's CUDA compiler ABI check.
  set(_VX_NVCC_PROBE "")
  if(DEFINED CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CUDA_COMPILER}")
    set(_VX_NVCC_PROBE "${CMAKE_CUDA_COMPILER}")
  elseif(DEFINED ENV{CUDACXX} AND EXISTS "$ENV{CUDACXX}")
    set(_VX_NVCC_PROBE "$ENV{CUDACXX}")
  else()
    set(_VX_NVCC_HINTS "")
    if(CUDAToolkit_ROOT)
      list(APPEND _VX_NVCC_HINTS "${CUDAToolkit_ROOT}/bin")
    endif()
    if(DEFINED ENV{CUDAToolkit_ROOT} AND NOT "$ENV{CUDAToolkit_ROOT}" STREQUAL "")
      list(APPEND _VX_NVCC_HINTS "$ENV{CUDAToolkit_ROOT}/bin")
    endif()
    if(DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
      list(APPEND _VX_NVCC_HINTS "$ENV{CUDA_PATH}/bin")
    endif()
    find_program(_VX_NVCC_FOUND nvcc
      HINTS ${_VX_NVCC_HINTS}
      PATHS "/usr/local/cuda/bin"
      NO_CACHE
    )
    if(_VX_NVCC_FOUND)
      set(_VX_NVCC_PROBE "${_VX_NVCC_FOUND}")
    endif()
  endif()
  set(_VX_NVCC_VER "")
  set(_VX_NVCC_GPU_CODES "")
  if(_VX_NVCC_PROBE)
    execute_process(
      COMMAND "${_VX_NVCC_PROBE}" --version
      RESULT_VARIABLE _VX_NVCC_V_RC
      OUTPUT_VARIABLE _VX_NVCC_V_OUT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_VX_NVCC_V_RC EQUAL 0 AND _VX_NVCC_V_OUT MATCHES "release ([0-9]+\\.[0-9]+)")
      set(_VX_NVCC_VER "${CMAKE_MATCH_1}")
    endif()
    execute_process(
      COMMAND "${_VX_NVCC_PROBE}" --list-gpu-code
      RESULT_VARIABLE _VX_NVCC_L_RC
      OUTPUT_VARIABLE _VX_NVCC_L_OUT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_VX_NVCC_L_RC EQUAL 0 AND _VX_NVCC_L_OUT)
      string(REGEX REPLACE "[\r\n]+" ";" _VX_NVCC_GPU_CODES "${_VX_NVCC_L_OUT}")
      list(TRANSFORM _VX_NVCC_GPU_CODES STRIP)
    endif()
  endif()

  if(_VX_NVCC_VER AND NOT CMAKE_CUDA_HOST_COMPILER AND "$ENV{CUDAHOSTCXX}" STREQUAL "")
    if(_VX_NVCC_VER VERSION_LESS "13.0")
      if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${_VX_NVCC_VER} needs GCC 13-14 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_VX_CUDA12_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${_VX_NVCC_VER} needs Clang 17-19 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_VX_CUDA12_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      elseif(MSVC AND MSVC_VERSION GREATER 1944)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${_VX_NVCC_VER} needs MSVC of Visual Studio 2022 (_MSC_VER 1930-1944, found ${MSVC_VERSION}). ${_VX_CUDA12_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      endif()
    elseif(_VX_NVCC_VER VERSION_LESS "13.2")
      if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${_VX_NVCC_VER} supports GCC 13-15 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_VX_CUDA13_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 21)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${_VX_NVCC_VER} supports Clang 17-20 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_VX_CUDA13_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      elseif(MSVC AND MSVC_VERSION GREATER 1944)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${_VX_NVCC_VER} supports MSVC of Visual Studio 2022 (_MSC_VER 1930-1944, found ${MSVC_VERSION}). ${_VX_CUDA13_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      endif()
    endif()
  endif()

  # Multi-arch SASS + PTX (compute_90, compute_120 for Hopper/Blackwell forward JIT), static CUDA runtime.
  # CUDA 12.9 builds sm_61..sm_121a (13 targets incl. Volta sm_70); CUDA 13.x+ automatically filters to supported sm_75+ targets.
  if(DEFINED VX_CUDA_ARCHS AND NOT DEFINED VX_CUDA_ARCH)
    set(VX_CUDA_ARCH "${VX_CUDA_ARCHS}")
  endif()
  if(NOT DEFINED VX_CUDA_ARCH)
    set(_VX_CANDIDATE_ARCHS "61-real;70-real;75-real;80-real;86-real;87-real;89-real;90a-real;100a-real;120a-real;121a-real;90-virtual;120-virtual")
    set(_VX_MULTI_ARCHS "")
    if(_VX_NVCC_GPU_CODES)
      foreach(_VX_CAND IN LISTS _VX_CANDIDATE_ARCHS)
        if(_VX_CAND MATCHES "^([0-9]+)a?-(real|virtual)$")
          if("sm_${CMAKE_MATCH_1}" IN_LIST _VX_NVCC_GPU_CODES)
            list(APPEND _VX_MULTI_ARCHS "${_VX_CAND}")
          endif()
        endif()
      endforeach()
    else()
      set(_VX_MULTI_ARCHS "${_VX_CANDIDATE_ARCHS}")
    endif()
    if(VX_NATIVE_ARCH)
      set(_VX_SMI_PATHS "")
      if(DEFINED ENV{SystemRoot} AND NOT "$ENV{SystemRoot}" STREQUAL "")
        list(APPEND _VX_SMI_PATHS "$ENV{SystemRoot}/System32")
      endif()
      if(DEFINED ENV{ProgramW6432} AND NOT "$ENV{ProgramW6432}" STREQUAL "")
        list(APPEND _VX_SMI_PATHS "$ENV{ProgramW6432}/NVIDIA Corporation/NVSMI")
      endif()
      list(APPEND _VX_SMI_PATHS "/usr/bin")
      find_program(_VX_NVIDIA_SMI nvidia-smi
        PATHS ${_VX_SMI_PATHS}
        NO_CACHE
      )
      set(_VX_DETECTED_ARCHS "")
      if(_VX_NVIDIA_SMI)
        execute_process(
          COMMAND "${_VX_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
          RESULT_VARIABLE _VX_SMI_RC
          OUTPUT_VARIABLE _VX_SMI_OUT
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
        )
        if(_VX_SMI_RC EQUAL 0 AND _VX_SMI_OUT)
          string(REGEX REPLACE "[\r\n]+" ";" _VX_SMI_LINES "${_VX_SMI_OUT}")
          foreach(_VX_CC_RAW IN LISTS _VX_SMI_LINES)
            string(STRIP "${_VX_CC_RAW}" _VX_CC)
            if(_VX_CC MATCHES "^([0-9]+)\\.([0-9]+)$")
              set(_VX_CC_NUM "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
              if(_VX_CC_NUM GREATER_EQUAL 61)
                if(_VX_CC_NUM STREQUAL "90" OR _VX_CC_NUM STREQUAL "100" OR _VX_CC_NUM STREQUAL "120" OR _VX_CC_NUM STREQUAL "121")
                  list(APPEND _VX_DETECTED_ARCHS "${_VX_CC_NUM}a-real")
                else()
                  list(APPEND _VX_DETECTED_ARCHS "${_VX_CC_NUM}-real")
                endif()
              endif()
            endif()
          endforeach()
          if(_VX_DETECTED_ARCHS)
            list(REMOVE_DUPLICATES _VX_DETECTED_ARCHS)
          endif()
        endif()
      endif()
      if(_VX_DETECTED_ARCHS)
        set(_VX_DETECTED_RAW "${_VX_DETECTED_ARCHS}")
        if(_VX_NVCC_GPU_CODES)
          set(_VX_FILTERED_DETECTED "")
          foreach(_VX_DET_ARCH IN LISTS _VX_DETECTED_ARCHS)
            if(_VX_DET_ARCH MATCHES "^([0-9]+)a?-(real|virtual)$")
              if("sm_${CMAKE_MATCH_1}" IN_LIST _VX_NVCC_GPU_CODES)
                list(APPEND _VX_FILTERED_DETECTED "${_VX_DET_ARCH}")
              else()
                message(WARNING "VX_NATIVE_ARCH: skipping detected GPU sm_${CMAKE_MATCH_1} because CUDA ${_VX_NVCC_VER} does not support offline compilation for it.")
              endif()
            endif()
          endforeach()
          if(NOT _VX_FILTERED_DETECTED)
            message(FATAL_ERROR "VX_NATIVE_ARCH: none of the locally detected GPUs are supported by CUDA ${_VX_NVCC_VER} (detected: ${_VX_DETECTED_RAW}). Pascal/Volta (sm_61/sm_70) require CUDA 12.8-12.9.")
          endif()
          set(_VX_DETECTED_ARCHS "${_VX_FILTERED_DETECTED}")
        endif()
        set(VX_CUDA_ARCH "${_VX_DETECTED_ARCHS}")
      else()
        message(WARNING "VX_NATIVE_ARCH=ON could not query nvidia-smi; falling back to multi-arch targets.")
        set(VX_CUDA_ARCH "${_VX_MULTI_ARCHS}")
      endif()
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "" AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
      set(VX_CUDA_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
    else()
      set(VX_CUDA_ARCH "${_VX_MULTI_ARCHS}")
    endif()
  endif()
  set(_VX_NORM_ARCHS "")
  foreach(_VX_ARCH_ITEM IN LISTS VX_CUDA_ARCH)
    string(STRIP "${_VX_ARCH_ITEM}" _VX_ARCH_ITEM)
    if(_VX_ARCH_ITEM MATCHES "^sm_([0-9]+a?)$")
      set(_VX_ARCH_ITEM "${CMAKE_MATCH_1}-real")
    elseif(_VX_ARCH_ITEM MATCHES "^compute_([0-9]+a?)$")
      set(_VX_ARCH_ITEM "${CMAKE_MATCH_1}-virtual")
    endif()
    if(_VX_ARCH_ITEM STREQUAL "native")
      set(_VX_SMI_NAT_PATHS "")
      if(DEFINED ENV{SystemRoot} AND NOT "$ENV{SystemRoot}" STREQUAL "")
        list(APPEND _VX_SMI_NAT_PATHS "$ENV{SystemRoot}/System32")
      endif()
      if(DEFINED ENV{ProgramW6432} AND NOT "$ENV{ProgramW6432}" STREQUAL "")
        list(APPEND _VX_SMI_NAT_PATHS "$ENV{ProgramW6432}/NVIDIA Corporation/NVSMI")
      endif()
      list(APPEND _VX_SMI_NAT_PATHS "/usr/bin")
      find_program(_VX_NVIDIA_SMI_NAT nvidia-smi
        PATHS ${_VX_SMI_NAT_PATHS}
        NO_CACHE
      )
      set(_VX_NAT_ITEMS "")
      if(_VX_NVIDIA_SMI_NAT)
        execute_process(
          COMMAND "${_VX_NVIDIA_SMI_NAT}" --query-gpu=compute_cap --format=csv,noheader
          RESULT_VARIABLE _VX_NS_RC
          OUTPUT_VARIABLE _VX_NS_OUT
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
        )
        if(_VX_NS_RC EQUAL 0 AND _VX_NS_OUT)
          string(REGEX REPLACE "[\r\n]+" ";" _VX_NS_LINES "${_VX_NS_OUT}")
          foreach(_VX_NS_RAW IN LISTS _VX_NS_LINES)
            string(STRIP "${_VX_NS_RAW}" _VX_NS_CC)
            if(_VX_NS_CC MATCHES "^([0-9]+)\\.([0-9]+)$")
              set(_VX_NS_NUM "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
              if(_VX_NS_NUM GREATER_EQUAL 61)
                if(_VX_NS_NUM STREQUAL "90" OR _VX_NS_NUM STREQUAL "100" OR _VX_NS_NUM STREQUAL "120" OR _VX_NS_NUM STREQUAL "121")
                  list(APPEND _VX_NAT_ITEMS "${_VX_NS_NUM}a-real")
                else()
                  list(APPEND _VX_NAT_ITEMS "${_VX_NS_NUM}-real")
                endif()
              endif()
            endif()
          endforeach()
          if(_VX_NAT_ITEMS)
            list(REMOVE_DUPLICATES _VX_NAT_ITEMS)
            if(_VX_NVCC_GPU_CODES)
              set(_VX_NAT_RAW "${_VX_NAT_ITEMS}")
              set(_VX_NAT_FILTERED "")
              foreach(_VX_NAT_A IN LISTS _VX_NAT_ITEMS)
                if(_VX_NAT_A MATCHES "^([0-9]+)a?-(real|virtual)$")
                  if("sm_${CMAKE_MATCH_1}" IN_LIST _VX_NVCC_GPU_CODES)
                    list(APPEND _VX_NAT_FILTERED "${_VX_NAT_A}")
                  else()
                    message(WARNING "VX_CUDA_ARCH=native: skipping detected GPU sm_${CMAKE_MATCH_1} because CUDA ${_VX_NVCC_VER} does not support offline compilation for it.")
                  endif()
                endif()
              endforeach()
              if(NOT _VX_NAT_FILTERED)
                message(FATAL_ERROR "VX_CUDA_ARCH=native: none of the locally detected GPUs are supported by CUDA ${_VX_NVCC_VER} (detected: ${_VX_NAT_RAW}). Pascal/Volta (sm_61/sm_70) require CUDA 12.8-12.9.")
              endif()
              set(_VX_NAT_ITEMS "${_VX_NAT_FILTERED}")
            endif()
          endif()
        endif()
      endif()
      if(NOT _VX_NAT_ITEMS)
        message(FATAL_ERROR "VX_CUDA_ARCH=native could not detect a supported GPU via nvidia-smi; pass an explicit architecture such as -DVX_CUDA_ARCH=70-real or 120a-real.")
      endif()
      list(APPEND _VX_NORM_ARCHS ${_VX_NAT_ITEMS})
    elseif(_VX_ARCH_ITEM STREQUAL "90-real")
      list(APPEND _VX_NORM_ARCHS "90a-real")
    elseif(_VX_ARCH_ITEM STREQUAL "100-real")
      list(APPEND _VX_NORM_ARCHS "100a-real")
    elseif(_VX_ARCH_ITEM STREQUAL "120-real")
      list(APPEND _VX_NORM_ARCHS "120a-real")
    elseif(_VX_ARCH_ITEM STREQUAL "121-real")
      list(APPEND _VX_NORM_ARCHS "121a-real")
    elseif(_VX_ARCH_ITEM STREQUAL "90" OR _VX_ARCH_ITEM STREQUAL "100" OR _VX_ARCH_ITEM STREQUAL "120" OR _VX_ARCH_ITEM STREQUAL "121")
      message(STATUS "VX_CUDA_ARCH: preserving '${_VX_ARCH_ITEM}' (SASS + PTX without 'a' tensor-core ISA extensions; pass '${_VX_ARCH_ITEM}a-real;${_VX_ARCH_ITEM}-virtual' for sm_${_VX_ARCH_ITEM}a instructions + PTX).")
      list(APPEND _VX_NORM_ARCHS "${_VX_ARCH_ITEM}")
    elseif(_VX_ARCH_ITEM MATCHES "^([0-9]+)a-virtual$")
      list(APPEND _VX_NORM_ARCHS "${CMAKE_MATCH_1}-virtual")
    elseif(NOT _VX_ARCH_ITEM STREQUAL "")
      list(APPEND _VX_NORM_ARCHS "${_VX_ARCH_ITEM}")
    endif()
  endforeach()
  set(VX_CUDA_ARCH "${_VX_NORM_ARCHS}")
  if(_VX_NVCC_GPU_CODES)
    foreach(_VX_REQ_ARCH IN LISTS VX_CUDA_ARCH)
      if(_VX_REQ_ARCH MATCHES "^([0-9]+)a?(-(real|virtual))?$")
        if(NOT "sm_${CMAKE_MATCH_1}" IN_LIST _VX_NVCC_GPU_CODES)
          message(FATAL_ERROR "CUDA ${_VX_NVCC_VER} (${_VX_NVCC_PROBE}) does not support sm_${CMAKE_MATCH_1} offline compilation (requested in VX_CUDA_ARCH='${VX_CUDA_ARCH}'). Pascal/Volta (sm_61/sm_70) require CUDA 12.8-12.9; CUDA 13.x+ supports Turing (sm_75) and newer.")
        endif()
      endif()
    endforeach()
  endif()
  if(VX_CUDA_ARCH MATCHES "(^|;)[0-9]+a(-|;|$)" AND CMAKE_VERSION VERSION_LESS "3.26")
    message(FATAL_ERROR "CUDA architecture 'a' targets (${VX_CUDA_ARCH}) require CMake >= 3.26 (found ${CMAKE_VERSION}); upgrade CMake or set -DVX_CUDA_ARCH=70-real.")
  endif()
  # Keep "120-virtual" (compute_120 PTX) intact for forward-compatible Blackwell JIT;
  # sm_100a / sm_120a / sm_121a arch-specific PTX in arch_policy.cuh is guarded by feature macros.
  set(CMAKE_CUDA_ARCHITECTURES "${VX_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(UNIX AND NOT CMAKE_CUDA_HOST_COMPILER AND "$ENV{CUDAHOSTCXX}" STREQUAL "" AND CMAKE_CXX_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "CUDA host compiler" FORCE)
  endif()
  if(MSVC)
    add_link_options(/NODEFAULTLIB:LIBCMT)
  endif()
  enable_language(CUDA)
  if(_VX_NVCC_VER AND CMAKE_CUDA_COMPILER_VERSION MATCHES "^([0-9]+\\.[0-9]+)")
    if(NOT "${CMAKE_MATCH_1}" STREQUAL "${_VX_NVCC_VER}")
      message(FATAL_ERROR "Pre-configure nvcc probe found CUDA ${_VX_NVCC_VER} (${_VX_NVCC_PROBE}), but CMake enabled CUDA ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER}). Pass -DCMAKE_CUDA_COMPILER=/path/to/nvcc or -DCUDAToolkit_ROOT=/path/to/cuda so both match.")
    endif()
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR "${CX_BRAND_NAME} requires CUDA >= 12.8 (CUDA 12.9 recommended for sm_61..sm_121a including Volta sm_70; CUDA 13.x+ supported for sm_75+; found nvcc ${CMAKE_CUDA_COMPILER_VERSION})")
  endif()
  set(_VX_CUDA_HOST_ID "${CMAKE_CXX_COMPILER_ID}")
  set(_VX_CUDA_HOST_VER "${CMAKE_CXX_COMPILER_VERSION}")
  set(_VX_CUDA_HOST_IS_MSVC "${MSVC}")
  set(_VX_CUDA_HOST_MSVC_VER "${MSVC_VERSION}")
  set(_VX_EFF_CUDA_HOST "${CMAKE_CUDA_HOST_COMPILER}")
  if(NOT _VX_EFF_CUDA_HOST AND NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
    set(_VX_EFF_CUDA_HOST "$ENV{CUDAHOSTCXX}")
  endif()
  if(_VX_EFF_CUDA_HOST AND NOT _VX_EFF_CUDA_HOST STREQUAL "${CMAKE_CXX_COMPILER}")
    execute_process(
      COMMAND "${_VX_EFF_CUDA_HOST}" --version
      RESULT_VARIABLE _VX_HC_RC
      OUTPUT_VARIABLE _VX_HC_OUT
      ERROR_VARIABLE _VX_HC_ERR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_STRIP_TRAILING_WHITESPACE
    )
    set(_VX_HC_TEXT "${_VX_HC_OUT}\n${_VX_HC_ERR}")
    if(_VX_HC_TEXT MATCHES "[Cc]lang version ([0-9]+(\\.[0-9]+)*)")
      set(_VX_CUDA_HOST_ID "Clang")
      set(_VX_CUDA_HOST_VER "${CMAKE_MATCH_1}")
      set(_VX_CUDA_HOST_IS_MSVC FALSE)
    elseif(_VX_HC_TEXT MATCHES "Optimizing Compiler Version ([0-9]+)\\.([0-9]+)")
      set(_VX_CUDA_HOST_ID "MSVC")
      set(_VX_CUDA_HOST_IS_MSVC TRUE)
      set(_VX_CUDA_HOST_MSVC_VER "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
    elseif(_VX_HC_RC EQUAL 0)
      execute_process(
        COMMAND "${_VX_EFF_CUDA_HOST}" -dumpfullversion -dumpversion
        RESULT_VARIABLE _VX_HCD_RC
        OUTPUT_VARIABLE _VX_HCD_OUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(_VX_HCD_RC EQUAL 0 AND _VX_HCD_OUT MATCHES "^([0-9]+(\\.[0-9]+)*)")
        set(_VX_CUDA_HOST_ID "GNU")
        set(_VX_CUDA_HOST_VER "${CMAKE_MATCH_1}")
        set(_VX_CUDA_HOST_IS_MSVC FALSE)
      endif()
    endif()
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
    if(_VX_CUDA_HOST_ID STREQUAL "GNU" AND _VX_CUDA_HOST_VER VERSION_GREATER_EQUAL 15)
      message(${_VX_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} needs GCC 13-14 (found ${_VX_CUDA_HOST_VER}). ${_VX_CUDA12_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
    elseif(_VX_CUDA_HOST_ID MATCHES "Clang" AND _VX_CUDA_HOST_VER VERSION_GREATER_EQUAL 20)
      message(${_VX_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} needs Clang 17-19 (found ${_VX_CUDA_HOST_VER}). ${_VX_CUDA12_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
    elseif(_VX_CUDA_HOST_IS_MSVC AND _VX_CUDA_HOST_MSVC_VER GREATER 1944)
      message(${_VX_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} needs MSVC of Visual Studio 2022 (_MSC_VER 1930-1944, found ${_VX_CUDA_HOST_MSVC_VER}). ${_VX_CUDA12_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
    endif()
  else()
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.2")
      if(_VX_CUDA_HOST_ID STREQUAL "GNU" AND _VX_CUDA_HOST_VER VERSION_GREATER_EQUAL 16)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} supports GCC 13-15 (found ${_VX_CUDA_HOST_VER}). ${_VX_CUDA13_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      elseif(_VX_CUDA_HOST_ID MATCHES "Clang" AND _VX_CUDA_HOST_VER VERSION_GREATER_EQUAL 21)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} supports Clang 17-20 (found ${_VX_CUDA_HOST_VER}). ${_VX_CUDA13_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      elseif(_VX_CUDA_HOST_IS_MSVC AND _VX_CUDA_HOST_MSVC_VER GREATER 1944)
        message(${_VX_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} supports MSVC of Visual Studio 2022 (_MSC_VER 1930-1944, found ${_VX_CUDA_HOST_MSVC_VER}). ${_VX_CUDA13_COMPILER_HINT}, pass -DVX_ALLOW_UNSUPPORTED_COMPILER=ON, or configure with -DVX_CUDA=OFF.")
      endif()
    endif()
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  list(LENGTH VX_CUDA_ARCH _VX_NUM_CUDA_ARCHS)
  if(NOT DEFINED VX_NVCC_THREADS)
    if(_VX_NUM_CUDA_ARCHS GREATER 2)
      set(VX_NVCC_THREADS 2)
    else()
      set(VX_NVCC_THREADS 0)
    endif()
  endif()
  string(APPEND CMAKE_CUDA_FLAGS " -Wno-deprecated-gpu-targets --threads ${VX_NVCC_THREADS}")  # cap per-TU ptxas fan-out on 13-arch fat builds
  if(NOT DEFINED CUDAToolkit_ROOT AND CMAKE_CUDA_COMPILER)
    get_filename_component(_VX_CUDA_BIN_DIR "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    get_filename_component(_VX_CUDA_TK_DIR "${_VX_CUDA_BIN_DIR}" DIRECTORY)
    if(EXISTS "${_VX_CUDA_TK_DIR}/include/cuda_runtime_api.h")
      set(CUDAToolkit_ROOT "${_VX_CUDA_TK_DIR}" CACHE PATH "CUDA Toolkit root matching CMAKE_CUDA_COMPILER" FORCE)
    endif()
  endif()
  find_package(CUDAToolkit REQUIRED)
  if(UNIX AND DEFINED CUDAToolkit_LIBRARY_DIR AND EXISTS "${CUDAToolkit_LIBRARY_DIR}")
    list(APPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    list(APPEND CMAKE_INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION MATCHES "^([0-9]+)\\.([0-9]+)")
    set(_VX_EFF_CUDA_MAJOR "${CMAKE_MATCH_1}")
    set(_VX_EFF_CUDA_MINOR "${CMAKE_MATCH_2}")
  else()
    set(_VX_EFF_CUDA_MAJOR "${CUDAToolkit_VERSION_MAJOR}")
    set(_VX_EFF_CUDA_MINOR "${CUDAToolkit_VERSION_MINOR}")
  endif()
  add_compile_definitions(
    VX_CUDA_VERSION_MAJOR=${_VX_EFF_CUDA_MAJOR}
    VX_CUDA_VERSION_MINOR=${_VX_EFF_CUDA_MINOR}
  )
endif()

# Host library: platform layer, core types, GGUF reader, model binding, probe (host side), plan.
add_library(vxhost STATIC
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/quant/dequant.cpp
  src/gguf/gguf.cpp
  src/model/qwen4exp.cpp
  src/nemochonk/nemochonk_ref.cpp
  src/nemochonk/nemochonk_cpu_moe.cpp
  src/probe/probe_host.cpp
  src/plan/ledger.cpp
  src/plan/vram_budget.cpp
  src/plan/loss_identity.cpp
  src/plan/loss_provenance.cpp
  src/ref/ref_model.cpp
  src/mem/market.cpp
  src/kern/registry.cpp
  src/vision/image.cpp
  src/vision/vision_model.cpp
)
target_include_directories(vxhost PUBLIC src)
target_include_directories(vxhost SYSTEM PRIVATE third_party)
if(WIN32)
  target_link_libraries(vxhost PUBLIC synchronization)
endif()
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(vxhost PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

add_executable(vx src/cli/vx_main.cpp)
target_link_libraries(vx PRIVATE vxhost)

if(VX_CUDA)
  # GPU side of the probe: device inventory (CUDA runtime + NVML loaded at run time) and link measurements.
  # S1 GPU execution skeleton (src/gpu/engine.cu holds every S1 kernel in one translation unit).
  if(CX_ENABLE_DFLASH2)
    set(_CX_DFLASH2_SRC src/spec/dflash2_cuda.cu)
  else()
    set(_CX_DFLASH2_SRC src/spec/dflash2_stub.cpp)
  endif()
  add_library(vxcuda STATIC
    src/probe/probe_cuda.cu
    src/gpu/engine.cu
    src/gpu/engine_s1_gemv.cu
    src/gpu/engine_dense_gemv_store.cu
    src/gpu/engine_dense_gemv_inject.cu
    src/gpu/engine_dense_gemv_inject_ss4.cu
    src/gpu/engine_dense_gemv_inject_t16.cu
    src/gpu/engine_dense_gemv_inject_t16_ss4.cu
    src/gpu/engine_dense_gemv_combine.cu
    src/gpu/engine_dense_gdn_input.cu
    src/gpu/engine_dense_expert.cu
    src/gpu/engine_dense_tc2.cu
    src/gpu/engine_hc3_expert.cu
    src/gpu/engine_kcheck.cu
    src/gpu/engine_pf_gemm.cu
    src/prefill/tpep_pf_ops.cu
    src/vision/vision_cuda.cu
    src/nemochonk/nemochonk_engine.cu
    src/nemochonk/nemochonk_backend.cpp
    ${_CX_DFLASH2_SRC})
  string(REPLACE ";" "," _VX_COMPILED_ARCHS_CSV "${VX_CUDA_ARCH}")
  target_compile_definitions(vxhost PUBLIC "VX_COMPILED_CUDA_ARCHS=\"${_VX_COMPILED_ARCHS_CSV}\"")
  target_compile_definitions(vxcuda PRIVATE VX_HAVE_CUDA=1)
  if(CUDAToolkit_BIN_DIR)
    target_compile_definitions(vxcuda PRIVATE "VX_CUDA_BIN_DIR=\"${CUDAToolkit_BIN_DIR}\"")
  endif()
  target_include_directories(vxcuda PUBLIC src)
  target_link_libraries(vxcuda PUBLIC vxhost CUDA::cudart_static)  # static runtime, no other CUDA library
  target_compile_definitions(vx PRIVATE VX_HAVE_CUDA=1)
  target_link_libraries(vx PRIVATE vxcuda)
  target_sources(vx PRIVATE src/cli/vx_gpu_cmd.cpp)
endif()
include(src/offload/offload.cmake)  # S3 offloading core (engine hook v1)
include(src/tier/tier.cmake)  # S5 memory tier (host modules; the engine side comes in through the S3 track)
include(src/spec/spec.cmake)
include(src/prefill/prefill.cmake)
include(src/serve/serve.cmake)
if(VX_CUDA)
  # Reuse the existing SHA-256 provider for fixed-loss model/plan identities.
  target_link_libraries(vxcuda PUBLIC vxserve)
endif()
if(MSVC)
  # Borrowed sources keep the existing W0 policy without conflicting W4/W0 flags.
  target_compile_options(vxserve_tp PRIVATE /WX-)
endif()
include(src/multi/multi.cmake)
cx_apply_arch_pack()  # S7 multi-card (pipeline stages, start-up candidate trial)
target_link_libraries(vx PRIVATE vxserve)
target_link_libraries(vx-spec PRIVATE vxserve)
if(VX_CUDA)
  target_sources(vx PRIVATE src/serve/gpu_backend.cpp)
endif()
enable_testing()

add_executable(vx-close-fixture tests/close_fixture.cpp)
target_include_directories(vx-close-fixture PRIVATE src)
target_link_libraries(vx-close-fixture PRIVATE vxserve)
if(MSVC)
  target_link_options(vx-close-fixture PRIVATE /STACK:8388608)
endif()
add_test(NAME vx-close-fixture COMMAND vx-close-fixture)

add_executable(vx-plan-fixture tests/plan_fixture.cpp)
target_include_directories(vx-plan-fixture PRIVATE src)
target_link_libraries(vx-plan-fixture PRIVATE vxhost vxserve)
if(VX_CUDA)
  target_compile_definitions(vx-plan-fixture PRIVATE VX_HAVE_CUDA=1)
  target_link_libraries(vx-plan-fixture PRIVATE vxcuda)
endif()
add_test(NAME vx-plan-fixture COMMAND vx-plan-fixture
  "${CMAKE_SOURCE_DIR}/README.md"
  "${CMAKE_SOURCE_DIR}/docs/PRECISION_MODES.md"
  "${CMAKE_SOURCE_DIR}/docs/CLI_AND_ENV.md")

add_executable(vx-gold-verify-input-fixture tests/gold_verify_input_fixture.cpp)
target_include_directories(vx-gold-verify-input-fixture PRIVATE src)
target_link_libraries(vx-gold-verify-input-fixture PRIVATE vxhost)
add_test(NAME vx-gold-verify-input-fixture COMMAND vx-gold-verify-input-fixture)

add_executable(vx-loss-policy-fixture tests/loss_policy_fixture.cpp)
target_include_directories(vx-loss-policy-fixture PRIVATE src)
target_link_libraries(vx-loss-policy-fixture PRIVATE vxhost)
add_test(NAME vx-loss-policy-fixture COMMAND vx-loss-policy-fixture)

add_executable(vx-p1-lease-bulk-fixture tests/p1_lease_bulk_fixture.cpp)
target_include_directories(vx-p1-lease-bulk-fixture PRIVATE src)
target_compile_definitions(vx-p1-lease-bulk-fixture PRIVATE VX_P1_BULK_CHECKS=1)
target_link_libraries(vx-p1-lease-bulk-fixture PRIVATE vxhost)
add_test(NAME vx-p1-lease-bulk-fixture COMMAND vx-p1-lease-bulk-fixture)

add_executable(vx-quant-30fmt-fixture tests/quant_30fmt_fixture.cpp)
target_include_directories(vx-quant-30fmt-fixture PRIVATE src)
target_link_libraries(vx-quant-30fmt-fixture PRIVATE vxhost)
add_test(NAME vx-quant-30fmt-fixture COMMAND vx-quant-30fmt-fixture)

add_executable(vx-vision-fixture tests/vision_fixture.cpp)
target_include_directories(vx-vision-fixture PRIVATE src)
target_link_libraries(vx-vision-fixture PRIVATE vxhost vxserve)
if(VX_CUDA)
  target_compile_definitions(vx-vision-fixture PRIVATE VX_HAVE_CUDA=1)
  target_link_libraries(vx-vision-fixture PRIVATE vxcuda)
endif()
add_test(NAME vx-vision-fixture COMMAND vx-vision-fixture)

add_executable(vx-nemochonk-fixture tests/nemochonk_fixture.cpp)
target_include_directories(vx-nemochonk-fixture PRIVATE src)
target_link_libraries(vx-nemochonk-fixture PRIVATE vxhost vxserve vxspec)
if(VX_CUDA)
  target_compile_definitions(vx-nemochonk-fixture PRIVATE VX_HAVE_CUDA=1)
  target_link_libraries(vx-nemochonk-fixture PRIVATE vxcuda)
endif()
add_test(NAME vx-nemochonk-fixture COMMAND vx-nemochonk-fixture)

add_executable(vx-serve-protocol-fixture tests/serve_protocol_fixture.cpp)
target_include_directories(vx-serve-protocol-fixture PRIVATE src)
target_link_libraries(vx-serve-protocol-fixture PRIVATE vxhost vxserve vxspec)
add_test(NAME vx-serve-protocol-fixture COMMAND vx-serve-protocol-fixture)

add_executable(vx-solo-fixture tests/solo_fixture.cpp)
target_include_directories(vx-solo-fixture PRIVATE src)
add_test(NAME vx-solo-fixture COMMAND vx-solo-fixture)

add_test(NAME vx-spec-selftest COMMAND vx-spec selftest)
add_test(NAME vx-bench-mock COMMAND vx bench --backend mock --n 1,2 --max-tokens 8)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  set(_VX_MTP_FETCH_TEST_ARGS
    --vx $<TARGET_FILE:vx>
    --script ${CMAKE_CURRENT_SOURCE_DIR}/scripts/vx_mtp_fetch.py
  )
  if(TARGET vx-spec)
    list(APPEND _VX_MTP_FETCH_TEST_ARGS --vx-spec $<TARGET_FILE:vx-spec>)
  endif()
  add_test(
    NAME vx-mtp-fetch-offline
    COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mtp_fetch_offline.py ${_VX_MTP_FETCH_TEST_ARGS}
  )
  set_tests_properties(vx-mtp-fetch-offline PROPERTIES TIMEOUT 60)
  add_test(
    NAME vx-pull-offline
    COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vx_pull_offline.py
      --vx $<TARGET_FILE:vx>
      --script ${CMAKE_CURRENT_SOURCE_DIR}/scripts/vx_pull.py
  )
  set_tests_properties(vx-pull-offline PROPERTIES TIMEOUT 60)
endif()

set_tests_properties(vx-plan-fixture PROPERTIES TIMEOUT 120)
set_tests_properties(vx-close-fixture PROPERTIES TIMEOUT 90)
set_tests_properties(
  vx-gold-verify-input-fixture
  vx-loss-policy-fixture
  vx-p1-lease-bulk-fixture
  vx-quant-30fmt-fixture
  vx-vision-fixture
  vx-nemochonk-fixture
  vx-serve-protocol-fixture
  vx-solo-fixture
  vx-spec-selftest
  vx-bench-mock
  PROPERTIES TIMEOUT 30
)

include(GNUInstallDirs)
set(_VX_INSTALL_BINS vx vx-serve vx-spec)
if(TARGET vx-tier)
  list(APPEND _VX_INSTALL_BINS vx-tier)
endif()
if(TARGET vx-prefill)
  list(APPEND _VX_INSTALL_BINS vx-prefill)
endif()
install(TARGETS ${_VX_INSTALL_BINS} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY assets/ DESTINATION "${CMAKE_INSTALL_DATADIR}/${CX_BRAND_SLUG}/assets")
install(PROGRAMS scripts/vx_mtp_fetch.py scripts/vx_pull.py DESTINATION "${CMAKE_INSTALL_DATADIR}/${CX_BRAND_SLUG}/scripts")
install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/${CX_BRAND_SLUG}")
