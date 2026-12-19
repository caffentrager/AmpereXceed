# Mistral 5 / NemoChonk Ampere sm_80/sm_86 native execution engine (src/mistral5).
# Include from top-level CMakeLists.txt after src/serve/serve.cmake and
# `target_link_libraries(vxcuda PUBLIC vxserve)` so vx, vx-serve, and vx-prefill
# all receive the Mistral5 CUDA engine, backend, and CLI helpers through vxcuda.
if(VX_CUDA)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_fitq1.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_backend.cpp
  )
endif()
