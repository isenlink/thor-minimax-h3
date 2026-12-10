cmake_minimum_required(VERSION 3.28)

if(UNIX AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(H3_CXX NAMES g++-15 g++-14 g++-13 g++)
  if(H3_CXX)
    set(CMAKE_CXX_COMPILER ${H3_CXX})
    set(CMAKE_CUDA_HOST_COMPILER ${H3_CXX})
  endif()
endif()
if(UNIX AND NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
endif()

project(h3 LANGUAGES CXX CUDA)

option(H3_TESTS "Build the tests" ON)
option(H3_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on h3 targets" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(CUDAToolkit REQUIRED)

set(H3_HAS_SM120A_ENABLED OFF)
set(_h3_120a_archs)
set(_h3_archs)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(NOT _arch MATCHES "^(native|all|all-major)$")
    list(APPEND _h3_archs ${_arch})
    continue()
  endif()
  foreach(_cc 120 121)
    try_compile(_compiled NO_CACHE SOURCE_FROM_CONTENT sm_${_cc}.cu
                "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == ${_cc}0\n#error h3: sm_${_cc} is built\n#endif\nint main() { return 0; }\n"
                LOG_DESCRIPTION "Does ${_arch} build sm_${_cc}?"
                CMAKE_FLAGS -DCMAKE_CUDA_ARCHITECTURES=${_arch} OUTPUT_VARIABLE _diagnostic)
    if(_diagnostic MATCHES "h3: sm_${_cc} is built")
      list(APPEND _h3_archs ${_cc})
    endif()
  endforeach()
endforeach()
foreach(_arch IN LISTS _h3_archs)
  if(_arch MATCHES "^(12[01])(a|f)?$")
    list(APPEND _h3_120a_archs ${CMAKE_MATCH_1})
  endif()
endforeach()
list(REMOVE_DUPLICATES _h3_120a_archs)
if(_h3_120a_archs AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
  set(H3_HAS_SM120A_ENABLED ON)
endif()

function(h3_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324)
    if(H3_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/bigobj>")
  else()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
    endif()
    if(H3_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
  endif()
  target_compile_options(${target} PRIVATE
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
  )
endfunction()

function(h3_library name)
  file(GLOB_RECURSE _sources CONFIGURE_DEPENDS ${ARGN})
  add_library(${name} STATIC ${_sources})
  h3_apply_warnings(${name})
endfunction()

h3_library(h3_core src/core/*.cpp src/core/*.cu)
target_include_directories(h3_core PUBLIC src include)
target_include_directories(h3_core SYSTEM PRIVATE third_party)
target_link_libraries(h3_core PUBLIC CUDA::cudart)
if(UNIX AND NOT APPLE)
  target_link_libraries(h3_core PRIVATE ${CMAKE_DL_LIBS})
endif()

file(GLOB_RECURSE _h3_kernel_sources CONFIGURE_DEPENDS src/kernels/*.cpp src/kernels/*.cu)
list(FILTER _h3_kernel_sources EXCLUDE REGEX "(^|/)w4a4_c\\.cu$")
set(_h3_kernel_120a_sources ${_h3_kernel_sources})
list(FILTER _h3_kernel_sources EXCLUDE REGEX "_120a\\.cu$")
list(FILTER _h3_kernel_120a_sources INCLUDE REGEX "_120a\\.cu$")
add_library(h3_kernels STATIC ${_h3_kernel_sources})
target_link_libraries(h3_kernels PUBLIC h3_core CUDA::cublasLt)
target_include_directories(h3_kernels SYSTEM PRIVATE third_party/cutlass/include)
h3_apply_warnings(h3_kernels)
if(EXISTS "/opt/venv/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.9")
  target_compile_definitions(h3_kernels PRIVATE H3_USE_CUDNN_SDPA=1)
  target_include_directories(h3_kernels SYSTEM PRIVATE
    /opt/venv/lib/python3.12/site-packages/include
    /opt/venv/lib/python3.12/site-packages/nvidia/cudnn/include
  )
  target_link_libraries(h3_kernels PUBLIC
    /opt/venv/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.9
    CUDA::nvrtc
  )
  target_link_options(h3_kernels INTERFACE "-Wl,-rpath,/opt/venv/lib/python3.12/site-packages/nvidia/cudnn/lib")
endif()
if(_h3_kernel_120a_sources AND H3_HAS_SM120A_ENABLED)
  add_library(h3_kernels_120a OBJECT ${_h3_kernel_120a_sources})
  target_include_directories(h3_kernels_120a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
  target_include_directories(h3_kernels_120a SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cutlass/include)
  set_target_properties(h3_kernels_120a PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.31")
    set_target_properties(h3_kernels_120a PROPERTIES CUDA_ARCHITECTURES "120f-real")
  elseif(CMAKE_VERSION VERSION_LESS "3.31")
    set_target_properties(h3_kernels_120a PROPERTIES CUDA_ARCHITECTURES OFF)
    foreach(_a IN LISTS _h3_120a_archs)
      target_compile_options(h3_kernels_120a PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
      )
    endforeach()
  else()
    set(_h3_120_real_archs)
    foreach(_a IN LISTS _h3_120a_archs)
      list(APPEND _h3_120_real_archs "${_a}a-real")
    endforeach()
    set_target_properties(h3_kernels_120a PROPERTIES CUDA_ARCHITECTURES "${_h3_120_real_archs}")
  endif()
  target_link_libraries(h3_kernels_120a PRIVATE h3_core)
  h3_apply_warnings(h3_kernels_120a)
  target_compile_definitions(h3_kernels PRIVATE H3_HAVE_SM120_ARCH=1)
  target_sources(h3_kernels PRIVATE $<TARGET_OBJECTS:h3_kernels_120a>)
endif()

file(GLOB h3_spark_sources CONFIGURE_DEPENDS src/kernels/attn/spark/*.cu)
list(FILTER h3_spark_sources EXCLUDE REGEX "reblock\\.cu$")
set_source_files_properties(${h3_spark_sources} PROPERTIES COMPILE_OPTIONS --use_fast_math)

h3_library(h3_gpu src/gpu/*.cpp)
target_link_libraries(h3_gpu PUBLIC h3_kernels)

h3_library(h3_plan src/plan/*.cpp src/plan/*.cu)
target_link_libraries(h3_plan PUBLIC h3_kernels)

h3_library(h3_lora src/lora/*.cpp src/lora/*.cu)
target_link_libraries(h3_lora PUBLIC h3_kernels)
target_include_directories(h3_lora SYSTEM PRIVATE third_party)

add_library(h3_nn STATIC
  src/nn/norm.cpp
  src/nn/linear.cpp
  src/nn/mlp.cpp
)
target_link_libraries(h3_nn PUBLIC h3_kernels h3_lora)
h3_apply_warnings(h3_nn)

add_library(h3_common STATIC
  src/models/common/graph.cpp
  src/models/common/sampler.cu
  src/models/common/quantize.cpp
  src/models/common/hessian.cu
  src/models/common/tokenizer.cpp
  src/models/common/fit.cpp
  src/models/common/tile.cpp
  src/models/common/resample.cpp
)
target_link_libraries(h3_common PUBLIC h3_nn h3_gpu h3_plan)
target_include_directories(h3_common SYSTEM PRIVATE third_party)
target_compile_definitions(h3_common PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
h3_apply_warnings(h3_common)

add_library(h3_engine_util STATIC
  src/engine/options.cpp
  src/engine/banner.cpp
  src/engine/media.cpp
  src/engine/inpaint.cpp
)
target_link_libraries(h3_engine_util PUBLIC h3_common)
target_include_directories(h3_engine_util SYSTEM PRIVATE third_party)
target_compile_definitions(h3_engine_util PRIVATE H3_STATIC H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
h3_apply_warnings(h3_engine_util)

add_library(h3_dit STATIC
  src/models/h3/layout.cpp
  src/models/h3/lora_policy.cpp
  src/models/h3/dit.cpp
  src/models/h3/dit_graph.cpp
  src/models/h3/dit_quantize.cpp
  src/models/h3/dit_weights.cpp
  src/models/h3/dit_sampler.cpp
  src/models/h3/dit_windowed.cpp
  src/models/h3/dwd_head.cpp
  src/models/h3/refmod.cpp
  src/models/h3/kernels/dit_embed.cu
  src/models/h3/kernels/dwd_kernels.cu
)
target_link_libraries(h3_dit PUBLIC h3_common)
target_include_directories(h3_dit SYSTEM PRIVATE third_party)
h3_apply_warnings(h3_dit)

add_library(h3_video_vae STATIC
  src/models/h3/video_vae.cpp
  src/models/h3/video_vae_encode.cpp
  src/models/h3/image_vae.cpp
  src/models/h3/kernels/video_vae_attn.cu
  src/models/h3/kernels/video_vae_patch.cu
  src/models/h3/kernels/video_vae_quant.cu
  src/models/h3/kernels/video_vae_w4a4.cu
  src/models/h3/kernels/image_vae_kernels.cu
)
target_link_libraries(h3_video_vae PUBLIC h3_common)
h3_apply_warnings(h3_video_vae)

add_library(h3_audio_vae STATIC
  src/models/h3/audio_vae.cpp
  src/models/h3/audio_vae_weights.cpp
  src/models/h3/kernels/audio_vae_kernels.cu
)
target_link_libraries(h3_audio_vae PUBLIC h3_common)
h3_apply_warnings(h3_audio_vae)

add_library(h3_qwen3vl STATIC
  src/models/qwen3vl/qwen3vl.cpp
  src/models/qwen3vl/qwen3vl_weights.cpp
  src/models/qwen3vl/qwen3vl_tokens.cpp
  src/models/qwen3vl/kernels/qwen3vl_kernels.cu
)
target_link_libraries(h3_qwen3vl PUBLIC h3_common)
target_include_directories(h3_qwen3vl SYSTEM PRIVATE third_party)
h3_apply_warnings(h3_qwen3vl)

set(H3_CODEC_GAZER_ROOT "" CACHE PATH "Prefix of patched FFmpeg 5.1 (codec_gazer) libs")
set(_h3_cg_ext "")
foreach(_cg_cand "${H3_CODEC_GAZER_ROOT}" "$ENV{H3_CODEC_GAZER_ROOT}" "$ENV{H3_DATA}/tools/codec_gazer")
  if(_cg_cand AND EXISTS "${_cg_cand}/lib/libavformat${CMAKE_SHARED_LIBRARY_SUFFIX}" AND EXISTS "${_cg_cand}/lib/libavcodec${CMAKE_SHARED_LIBRARY_SUFFIX}" AND EXISTS "${_cg_cand}/lib/libavutil${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(_h3_cg_dir "${_cg_cand}")
    set(_h3_cg_ext "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    break()
  elseif(_cg_cand AND EXISTS "${_cg_cand}/lib/libavformat.a" AND EXISTS "${_cg_cand}/lib/libavcodec.a" AND EXISTS "${_cg_cand}/lib/libavutil.a")
    set(_h3_cg_dir "${_cg_cand}")
    set(_h3_cg_ext ".a")
    break()
  endif()
endforeach()

add_library(h3_h3_pipeline STATIC
  src/models/h3/options.cpp
  src/models/h3/geometry.cpp
  src/models/h3/pack.cpp
  src/models/h3/request.cpp
  src/models/h3/cache.cpp
  src/models/h3/codecs.cpp
  src/models/h3/codecopsd.cpp
  src/models/h3/prompt_format.cpp
  src/models/h3/refmod_build.cpp
  src/models/h3/pipeline.cpp
)
target_link_libraries(h3_h3_pipeline PUBLIC h3_dit h3_video_vae h3_audio_vae h3_qwen3vl h3_engine_util)
target_include_directories(h3_h3_pipeline SYSTEM PRIVATE third_party)
target_compile_definitions(h3_h3_pipeline PRIVATE H3_STATIC H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
if(_h3_cg_dir)
  target_include_directories(h3_h3_pipeline SYSTEM PRIVATE "${_h3_cg_dir}/include")
  target_compile_definitions(h3_h3_pipeline PRIVATE H3_HAVE_CODEC_GAZER=1)
  target_link_libraries(h3_h3_pipeline PUBLIC
    "${_h3_cg_dir}/lib/libavformat${_h3_cg_ext}"
    "${_h3_cg_dir}/lib/libavcodec${_h3_cg_ext}"
    "${_h3_cg_dir}/lib/libavutil${_h3_cg_ext}"
  )
  if(UNIX)
    target_link_libraries(h3_h3_pipeline PUBLIC m pthread)
  endif()
endif()
h3_apply_warnings(h3_h3_pipeline)

add_library(h3_engine_core_obj OBJECT
  src/engine/engine.cpp
)
target_link_libraries(h3_engine_core_obj PUBLIC h3_engine_util)
target_compile_definitions(h3_engine_core_obj PRIVATE H3_STATIC)
h3_apply_warnings(h3_engine_core_obj)

add_library(h3_engine_core STATIC $<TARGET_OBJECTS:h3_engine_core_obj> src/engine/c_api.cpp)
target_link_libraries(h3_engine_core PUBLIC h3_engine_util)
target_compile_definitions(h3_engine_core PUBLIC H3_STATIC)
h3_apply_warnings(h3_engine_core)

add_library(h3_engine_deps INTERFACE)
target_link_libraries(h3_engine_deps INTERFACE h3_h3_pipeline h3_engine_util)

add_library(h3_engine STATIC $<TARGET_OBJECTS:h3_engine_core_obj> src/engine/registry.cpp src/engine/c_api.cpp)
target_link_libraries(h3_engine PUBLIC h3_engine_deps)
target_compile_definitions(h3_engine PUBLIC H3_STATIC)
h3_apply_warnings(h3_engine)

add_library(h3 SHARED $<TARGET_OBJECTS:h3_engine_core_obj> src/engine/registry.cpp src/engine/c_api.cpp)
target_include_directories(h3 PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(h3 PRIVATE h3_engine_deps)
target_compile_definitions(h3 PRIVATE H3_BUILDING_SHARED)
h3_apply_warnings(h3)
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/h3.map" "{\n  global: h3_*;\n  local: *;\n};\n")
  target_link_options(h3 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/h3.map")
  set_target_properties(h3 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

add_library(tela_w4a4 SHARED
  src/core/check.cpp
  src/core/os.cpp
  src/kernels/linear/int4_quant.cu
  src/kernels/linear/int4_gemm.cu
  src/kernels/linear/w4a8_gemm.cu
  src/kernels/linear/blas.cpp
  src/kernels/linear/w4a4_c.cu
)
target_compile_definitions(tela_w4a4 PRIVATE TELA_W4A4_BUILDING_SHARED)
target_include_directories(tela_w4a4
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(tela_w4a4 PRIVATE CUDA::cublasLt)
h3_apply_warnings(tela_w4a4)
set_target_properties(tela_w4a4 PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map" "{\n  global: tela_w4a4_*; tela_w4a8_*;\n  local: *;\n};\n")
  target_link_options(tela_w4a4 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map")
  set_target_properties(tela_w4a4 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

add_executable(h3-cli
  apps/tela/main.cpp
  apps/tela/render.cpp
  apps/tela/quantize.cpp
  apps/tela/refmod.cpp
  apps/tela/serve.cpp
  apps/tela/preview.cpp
)
set_target_properties(h3-cli PROPERTIES OUTPUT_NAME tela)
target_include_directories(h3-cli PRIVATE apps/tela)
target_include_directories(h3-cli SYSTEM PRIVATE third_party)
if(WIN32)
  target_link_libraries(h3-cli PRIVATE ws2_32)
endif()

add_executable(h3-validate apps/validate/main.cpp)
set(_h3_apps h3-cli h3-validate)

if(TARGET CUDA::nvml)
  add_executable(h3-bench apps/bench/main.cpp)
  target_link_libraries(h3-bench PRIVATE CUDA::nvml)
  file(GLOB_RECURSE h3_vendored CONFIGURE_DEPENDS RELATIVE ${PROJECT_SOURCE_DIR}
    third_party/*.cu third_party/*.cuh third_party/*.cpp third_party/*.cc third_party/*.h third_party/*.hpp third_party/*.inl)
  list(FILTER h3_vendored EXCLUDE REGEX "^third_party/(nlohmann|cutlass)/")
  list(APPEND h3_vendored "third_party/cutlass/ (CUTLASS headers: the INT8 GEMM)")
  set(h3_vendored_lines "")
  foreach(path ${h3_vendored})
    string(APPEND h3_vendored_lines "\"${path}\",\n")
  endforeach()
  file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/vendored.inc CONTENT "${h3_vendored_lines}" @ONLY)
  target_include_directories(h3-bench PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  list(APPEND _h3_apps h3-bench)
endif()

foreach(app ${_h3_apps})
  target_link_libraries(${app} PRIVATE h3_engine)
  h3_apply_warnings(${app})
  if(UNIX AND NOT APPLE)
    set_target_properties(${app} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
  endif()
endforeach()

if(NOT WIN32 AND EXISTS "${PROJECT_SOURCE_DIR}/../tools/vram_balloon.cu")
  add_executable(vram_balloon "${PROJECT_SOURCE_DIR}/../tools/vram_balloon.cu")
  target_link_libraries(vram_balloon PRIVATE CUDA::cudart)
  h3_apply_warnings(vram_balloon)
endif()

install(TARGETS h3-cli RUNTIME DESTINATION bin)
install(TARGETS h3 tela_w4a4
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/h3 DESTINATION include)
install(DIRECTORY assets/ DESTINATION assets)
install(DIRECTORY presets/ DESTINATION presets)

if(UNIX)
  install(CODE "
    file(CREATE_LINK libh3${CMAKE_SHARED_LIBRARY_SUFFIX} \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/libtela${CMAKE_SHARED_LIBRARY_SUFFIX}\" SYMBOLIC)
  ")
elseif(WIN32)
  install(CODE "
    file(COPY_FILE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/h3.dll\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/tela.dll\")
  ")
endif()

if(H3_TESTS)
  enable_testing()

  add_library(h3_test_support INTERFACE)
  target_include_directories(h3_test_support INTERFACE
    ${PROJECT_SOURCE_DIR}/tests
    ${PROJECT_SOURCE_DIR}/apps/tela
    ${PROJECT_SOURCE_DIR}/apps/bench
  )
  target_include_directories(h3_test_support SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party
  )
  target_link_libraries(h3_test_support INTERFACE h3_gpu)

  function(h3_add_test label name rel_src)
    set(_full_src "${PROJECT_SOURCE_DIR}/${rel_src}")
    if(NOT EXISTS "${_full_src}")
      message(FATAL_ERROR "Missing test source: ${_full_src}")
    endif()
    add_executable(test_${name} "${_full_src}")
    target_link_libraries(test_${name} PRIVATE h3_test_support ${ARGN})
    h3_apply_warnings(test_${name})
    if(label STREQUAL "l0" AND NOT MSVC)
      target_compile_options(test_${name} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>")
    endif()
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS "${label}" SKIP_RETURN_CODE 77)
    if(label STREQUAL "l0" OR label STREQUAL "l1")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endfunction()

  h3_add_test(cpu audio_vae_resample tests/cpu/audio_vae_resample.cpp h3_audio_vae)
  h3_add_test(cpu bench_samples tests/cpu/bench_samples.cpp)
  h3_add_test(cpu core_arena tests/cpu/core_arena.cpp h3_core)
  h3_add_test(cpu core_duty tests/cpu/core_duty.cpp h3_core)
  h3_add_test(cpu core_oom_report tests/cpu/core_oom_report.cpp h3_core)
  h3_add_test(cpu core_os tests/cpu/core_os.cpp h3_core)
  h3_add_test(cpu core_safetensors tests/cpu/core_safetensors.cpp h3_core)
  h3_add_test(cpu core_safetensors_sharded tests/cpu/core_safetensors_sharded.cpp h3_core)
  h3_add_test(cpu engine_banner tests/cpu/engine_banner.cpp h3_engine_util)
  h3_add_test(cpu engine_cache tests/cpu/engine_cache.cpp h3_engine)
  h3_add_test(cpu engine_capabilities tests/cpu/engine_capabilities.cpp h3_engine)
  h3_add_test(cpu engine_codecopsd tests/cpu/engine_codecopsd.cpp h3_engine)
  h3_add_test(cpu engine_geometry tests/cpu/engine_geometry.cpp h3_engine)
  h3_add_test(cpu engine_inpaint tests/cpu/engine_inpaint.cpp h3_engine)
  h3_add_test(cpu engine_media tests/cpu/engine_media.cpp h3_engine_util)
  h3_add_test(cpu engine_modalities_samplers tests/cpu/engine_modalities_samplers.cpp h3_engine)
  h3_add_test(cpu engine_options tests/cpu/engine_options.cpp h3_engine)
  add_dependencies(test_engine_options h3-cli)
  h3_add_test(cpu engine_output_name tests/cpu/engine_output_name.cpp h3_engine)
  h3_add_test(cpu engine_pack tests/cpu/engine_pack.cpp h3_engine)
  h3_add_test(cpu engine_preview tests/cpu/engine_preview.cpp h3_engine)
  target_sources(test_engine_preview PRIVATE apps/tela/preview.cpp)
  h3_add_test(cpu engine_preview_hud tests/cpu/engine_preview_hud.cpp h3_engine)
  target_sources(test_engine_preview_hud PRIVATE apps/tela/preview.cpp)
  h3_add_test(cpu engine_registry tests/cpu/engine_registry.cpp h3_engine)
  h3_add_test(cpu engine_request tests/cpu/engine_request.cpp h3_engine)
  h3_add_test(cpu engine_serve tests/cpu/engine_serve.cpp h3_engine)
  h3_add_test(cpu engine_switch_cpu tests/cpu/engine_switch_cpu.cpp h3_engine_util)
  h3_add_test(cpu gpu_dram_peak tests/cpu/gpu_dram_peak.cpp h3_gpu)
  h3_add_test(cpu gpu_pick tests/cpu/gpu_pick.cpp h3_gpu h3_engine)
  h3_add_test(cpu kernels_linear_int4_hsvd tests/cpu/kernels_linear_int4_hsvd.cpp h3_kernels)
  h3_add_test(cpu kernels_nvfp4_format tests/cpu/kernels_nvfp4_format.cpp h3_kernels h3_engine)
  h3_add_test(cpu kernels_w4a4_c tests/cpu/kernels_w4a4_c.cpp h3_kernels tela_w4a4)
  h3_add_test(cpu layout_regroup tests/cpu/layout_regroup.cpp h3_dit)
  h3_add_test(cpu lora_kohya tests/cpu/lora_kohya.cpp h3_lora h3_dit)
  h3_add_test(cpu model_linears tests/cpu/model_linears.cpp h3_dit)
  h3_add_test(cpu model_modulation tests/cpu/model_modulation.cpp h3_dit h3_engine)
  h3_add_test(cpu model_nvfp4_cache tests/cpu/model_nvfp4_cache.cpp h3_dit h3_engine)
  h3_add_test(cpu model_pdd tests/cpu/model_pdd.cpp h3_dit h3_engine h3_qwen3vl)
  h3_add_test(cpu model_pih3_adapter tests/cpu/model_pih3_adapter.cpp h3_dit h3_engine)
  h3_add_test(cpu model_refmod tests/cpu/model_refmod.cpp h3_dit h3_engine)
  h3_add_test(cpu model_sampler_names tests/cpu/model_sampler_names.cpp h3_dit)
  h3_add_test(cpu model_w4a4_checkpoint tests/cpu/model_w4a4_checkpoint.cpp h3_dit)
  h3_add_test(cpu plan_make tests/cpu/plan_make.cpp h3_plan h3_engine)
  h3_add_test(cpu plan_ratios tests/cpu/plan_ratios.cpp h3_plan)
  h3_add_test(cpu text_encoder_nvfp4 tests/cpu/text_encoder_nvfp4.cpp h3_qwen3vl h3_engine)
  h3_add_test(cpu text_encoder_tokenizer tests/cpu/text_encoder_tokenizer.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(cpu text_encoder_tokens tests/cpu/text_encoder_tokens.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(cpu text_encoder_w4a8 tests/cpu/text_encoder_w4a8.cpp h3_qwen3vl h3_engine)
  h3_add_test(cpu vae_fit tests/cpu/vae_fit.cpp h3_video_vae)
  h3_add_test(cpu vae_image tests/cpu/vae_image.cpp h3_video_vae h3_engine)
  h3_add_test(cpu vae_seam tests/cpu/vae_seam.cpp h3_video_vae)

  h3_add_test(l0 core_heap tests/l0/core_heap.cu h3_core)
  h3_add_test(l0 core_heap_alloc tests/l0/core_heap_alloc.cpp h3_core)
  h3_add_test(l0 core_heap_lifecycle tests/l0/core_heap_lifecycle.cpp h3_engine)
  h3_add_test(l0 core_io tests/l0/core_io.cu h3_core)
  h3_add_test(l0 engine_switch_lifecycle tests/l0/engine_switch_lifecycle.cpp h3_engine_core)
  h3_add_test(l0 gpu_read tests/l0/gpu_read.cpp h3_gpu)
  h3_add_test(l0 kernels_attn_dense tests/l0/kernels_attn_dense.cpp h3_kernels)
  h3_add_test(l0 kernels_attn_fp4 tests/l0/kernels_attn_fp4.cpp h3_kernels)
  h3_add_test(l0 kernels_attn_oracle tests/l0/kernels_attn_oracle.cpp h3_kernels)
  h3_add_test(l0 kernels_attn_spark tests/l0/kernels_attn_spark.cpp h3_kernels)
  h3_add_test(l0 kernels_conv_convolve tests/l0/kernels_conv_convolve.cpp h3_kernels)
  h3_add_test(l0 kernels_conv_prepare tests/l0/kernels_conv_prepare.cpp h3_kernels)
  h3_add_test(l0 kernels_embed tests/l0/kernels_embed.cpp h3_kernels h3_dit)
  h3_add_test(l0 kernels_flash tests/l0/kernels_flash.cpp h3_kernels)
  h3_add_test(l0 kernels_hessian_gptq tests/l0/kernels_hessian_gptq.cpp h3_kernels h3_dit)
  h3_add_test(l0 kernels_linear_bf16 tests/l0/kernels_linear_bf16.cu h3_kernels)
  h3_add_test(l0 kernels_linear_calibrate_int4 tests/l0/kernels_linear_calibrate_int4.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_int4 tests/l0/kernels_linear_int4.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_int8 tests/l0/kernels_linear_int8.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_norm tests/l0/kernels_linear_norm.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_nvfp4 tests/l0/kernels_linear_nvfp4.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_w4a8 tests/l0/kernels_linear_w4a8.cu h3_kernels)
  h3_add_test(l0 kernels_norm tests/l0/kernels_norm.cpp h3_kernels)
  h3_add_test(l0 kernels_roofline tests/l0/kernels_roofline.cu h3_kernels h3_video_vae h3_qwen3vl)
  h3_add_test(l0 lora_ref_branch tests/l0/lora_ref_branch.cu h3_lora)
  h3_add_test(l0 lora_row_offset tests/l0/lora_row_offset.cu h3_nn)
  h3_add_test(l0 model_cuda_graph tests/l0/model_cuda_graph.cpp h3_dit)
  h3_add_test(l0 model_weight_backing tests/l0/model_weight_backing.cpp h3_dit)
  h3_add_test(l0 nn_primitives tests/l0/nn_primitives.cpp h3_nn)
  h3_add_test(l0 nvfp4_parity tests/l0/nvfp4_parity.cpp h3_dit)
  h3_add_test(l0 text_encoder_kernels tests/l0/text_encoder_kernels.cpp h3_qwen3vl)
  h3_add_test(l0 vae_dec_attn tests/l0/vae_dec_attn.cpp h3_video_vae)

  h3_add_test(l1 audio_vae_decode tests/l1/audio_vae_decode.cpp h3_audio_vae)
  h3_add_test(l1 audio_vae_encode tests/l1/audio_vae_encode.cpp h3_audio_vae)
  h3_add_test(l1 core_ring tests/l1/core_ring.cu h3_core)
  h3_add_test(l1 engine_render tests/l1/engine_render.cpp h3_engine)
  h3_add_test(l1 kernels_attn_reblock tests/l1/kernels_attn_reblock.cpp h3_kernels)
  h3_add_test(l1 kernels_embed_golden tests/l1/kernels_embed_golden.cpp h3_kernels h3_dit)
  h3_add_test(l1 kernels_linear_bf16_golden tests/l1/kernels_linear_bf16_golden.cu h3_kernels)
  h3_add_test(l1 kernels_linear_int8_golden tests/l1/kernels_linear_int8_golden.cpp h3_kernels)
  h3_add_test(l1 kernels_norm_golden tests/l1/kernels_norm_golden.cpp h3_kernels)
  h3_add_test(l1 model_block tests/l1/model_block.cpp h3_dit h3_engine)
  h3_add_test(l1 model_load tests/l1/model_load.cpp h3_dit)
  h3_add_test(l1 model_lora_fold tests/l1/model_lora_fold.cu h3_dit)
  h3_add_test(l1 model_reuse tests/l1/model_reuse.cpp h3_dit h3_engine)
  h3_add_test(l1 model_sampler tests/l1/model_sampler.cpp h3_dit)
  h3_add_test(l1 plan_cache tests/l1/plan_cache.cu h3_plan)
  h3_add_test(l1 text_encoder_bf16_parity tests/l1/text_encoder_bf16_parity.cpp h3_qwen3vl)
  h3_add_test(l1 text_encoder_encode tests/l1/text_encoder_encode.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(l1 text_encoder_layer tests/l1/text_encoder_layer.cpp h3_qwen3vl)
  h3_add_test(l1 text_encoder_nvfp4_parity tests/l1/text_encoder_nvfp4_parity.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(l1 text_encoder_vision tests/l1/text_encoder_vision.cpp h3_qwen3vl)
  h3_add_test(l1 text_encoder_w4a8_parity tests/l1/text_encoder_w4a8_parity.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(l1 text_encoder_weights tests/l1/text_encoder_weights.cpp h3_qwen3vl)
  h3_add_test(l1 vae_decode tests/l1/vae_decode.cpp h3_video_vae)
  h3_add_test(l1 vae_encode tests/l1/vae_encode.cpp h3_video_vae)
  h3_add_test(l1 vae_image_decode tests/l1/vae_image_decode.cpp h3_video_vae h3_engine)
endif()
