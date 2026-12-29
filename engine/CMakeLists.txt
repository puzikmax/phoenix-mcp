cmake_minimum_required(VERSION 3.20)
project(npu_encoder VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Self-contained third-party runtime: vendored under engine/third_party/ so the
# engine builds and runs without the sibling `npu` repository.
#   third_party/npu_xdna/ - npu_xdna_bridge runtime sources (xdna_bridge,
#                           weight registry, gguf reader, prepack) + headers
#   third_party/xrt/      - XRT C++ headers, xrt_coreutil.{lib,def,dll}
set(XRT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xrt")
set(NPU_XDNA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/npu_xdna")

if(NOT EXISTS "${NPU_XDNA_ROOT}/src/backend/xdna/xdna_bridge.cpp")
    message(FATAL_ERROR "missing vendored runtime: ${NPU_XDNA_ROOT}/src/backend/xdna/xdna_bridge.cpp")
endif()
if(NOT EXISTS "${XRT_ROOT}/lib/xrt_coreutil.lib")
    message(FATAL_ERROR "missing vendored XRT library: ${XRT_ROOT}/lib/xrt_coreutil.lib")
endif()

# Static npu_xdna_bridge library (same composition as the upstream target),
# used by gemm_bench / ctx_probe only; the daemon and unified_bench use the
# engine-local XRT driver in src/npu_ctx.cpp.
add_library(npu_xdna_bridge STATIC
    ${NPU_XDNA_ROOT}/src/backend/xdna/xdna_bridge.cpp
    ${NPU_XDNA_ROOT}/src/backend/xdna/npu_weight_registry.cpp
    ${NPU_XDNA_ROOT}/src/runtime/gguf_reader.c
    ${NPU_XDNA_ROOT}/src/runtime/prepack.c
)
target_include_directories(npu_xdna_bridge PUBLIC
    ${NPU_XDNA_ROOT}/src
    ${XRT_ROOT}/include
)
target_include_directories(npu_xdna_bridge PRIVATE
    ${NPU_XDNA_ROOT}
)
target_compile_definitions(npu_xdna_bridge PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_link_libraries(npu_xdna_bridge PUBLIC
    ${XRT_ROOT}/lib/xrt_coreutil.lib)

# Copy the XRT runtime DLL next to each built executable (no PATH setup needed).
function(copy_xrt_runtime target_name)
    add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${XRT_ROOT}/bin/xrt_coreutil.dll"
            "$<TARGET_FILE_DIR:${target_name}>/xrt_coreutil.dll"
    )
endfunction()

# Kernel verification + benchmark harness (Phase 2.1).
add_executable(gemm_bench tools/gemm_bench.cpp)
target_link_libraries(gemm_bench PRIVATE npu_xdna_bridge)
target_compile_definitions(gemm_bench PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(gemm_bench PRIVATE /utf-8)
endif()
copy_xrt_runtime(gemm_bench)

# hw_context limit / context-switch cost probe.
add_executable(ctx_probe tools/ctx_probe.cpp)
target_link_libraries(ctx_probe PRIVATE npu_xdna_bridge)
target_compile_definitions(ctx_probe PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(ctx_probe PRIVATE /utf-8)
endif()
copy_xrt_runtime(ctx_probe)

# Unified single-PDI kernel bench: all 12 modes (e5-small or Qwen3 preset) on
# ONE hw_context.
add_executable(unified_bench
    tools/unified_bench.cpp
    src/npu_ctx.cpp
)
target_include_directories(unified_bench PRIVATE
    src
    ${XRT_ROOT}/include
)
target_link_libraries(unified_bench PRIVATE
    ${XRT_ROOT}/lib/xrt_coreutil.lib
    ws2_32
)
target_compile_definitions(unified_bench PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(unified_bench PRIVATE /utf-8 /arch:AVX2)
endif()
copy_xrt_runtime(unified_bench)

# Async double-slot BO overlap probe (host epilogue of slot A vs NPU slot B).
add_executable(async_probe
    tools/async_probe.cpp
    src/npu_ctx.cpp
)
target_include_directories(async_probe PRIVATE
    src
    ${XRT_ROOT}/include
)
target_link_libraries(async_probe PRIVATE
    ${XRT_ROOT}/lib/xrt_coreutil.lib
    ws2_32
)
target_compile_definitions(async_probe PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(async_probe PRIVATE /utf-8 /arch:AVX2)
endif()
copy_xrt_runtime(async_probe)

# npu-encoder daemon (Phase 2.2/2.3): e5-small and Qwen3-Embedding-0.6B forward
# on NPU + HTTP API (model auto-detected from config.json model_type).
# Uses engine-local single-hw_context XRT driver (src/npu_ctx.cpp): the unified
# parametric kernel (gemm_i8_unified.py --preset e5-small|qwen3-embedding-0.6b)
# hosts 12 instruction streams on one PDI.
add_executable(npu_encoder
    src/main.cpp
    src/embed.cpp
    src/e5.cpp
    src/qwen3.cpp
    src/search.cpp
    src/json.cpp
    src/safetensors.cpp
    src/http.cpp
    src/npu_ctx.cpp
)
target_include_directories(npu_encoder PRIVATE
    src
    ${XRT_ROOT}/include
)
target_link_libraries(npu_encoder PRIVATE
    ${XRT_ROOT}/lib/xrt_coreutil.lib
    ws2_32
)
target_compile_definitions(npu_encoder PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(npu_encoder PRIVATE /utf-8 /arch:AVX2)
endif()
set_target_properties(npu_encoder PROPERTIES OUTPUT_NAME "npu-encoder")
copy_xrt_runtime(npu_encoder)
