# AmpereXceed sm_80/sm_86 (A100, CMP 170HX, RTX 30xx) architecture optimization pack
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")
if(TARGET vxcuda)
  target_sources(vxcuda PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/pf_imma_sm86.cu"
    "${CMAKE_CURRENT_LIST_DIR}/pf_attn_gdn_sm86.cu")
endif()
