# Standalone Loop4-HC tests; the model and the installed engine are not needed.
cmake_minimum_required(VERSION 3.18)
project(q4_loop4hc_tests LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
get_filename_component(engine_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(q4lite "${engine_root}/src/q4lite")
set(q4tests "${engine_root}/tests/q4lite")

set(LOOP4HC_WEIGHTS "" CACHE FILEPATH "Loop4-HC v3.0 zero-LoRA FP32 safetensors")
set(LOOP4HC_JSON "" CACHE FILEPATH "Matching Loop4-HC configuration JSON")
set(LOOP4HC_REFERENCE "" CACHE FILEPATH "Vectors from generate_loop4hc_reference.py")
set(LOOP4HC_SHA256 "9f0f2f9bed59464da6517f306fb074369ce13741924af9cb97b3595462e99214"
    CACHE STRING "Trusted SHA-256 of the checkpoint")

add_library(q4_loop4hc_sidecar STATIC "${q4lite}/loop4hc_sidecar.cpp")
target_include_directories(q4_loop4hc_sidecar PUBLIC "${q4lite}" PRIVATE "${engine_root}/include")
add_executable(loop4hc_mode_test "${q4tests}/loop4hc_mode_test.cpp")
target_include_directories(loop4hc_mode_test PRIVATE "${q4lite}")
add_executable(loop4hc_loader_test "${q4tests}/loop4hc_loader_test.cpp")
target_link_libraries(loop4hc_loader_test PRIVATE q4_loop4hc_sidecar)

add_library(q4_loop4hc_bridge STATIC "${q4lite}/loop4hc_bridge.cu")
target_link_libraries(q4_loop4hc_bridge PUBLIC q4_loop4hc_sidecar)
add_executable(loop4hc_workspace_test "${q4tests}/loop4hc_workspace_test.cu")
target_link_libraries(loop4hc_workspace_test PRIVATE q4_loop4hc_bridge)
add_executable(loop4hc_mixer_test "${q4tests}/loop4hc_mixer_test.cu")
target_link_libraries(loop4hc_mixer_test PRIVATE q4_loop4hc_bridge)
add_executable(loop4hc_bench "${q4tests}/loop4hc_bench.cu")
target_link_libraries(loop4hc_bench PRIVATE q4_loop4hc_bridge)
add_executable(loop4hc_forward_test "${q4tests}/loop4hc_forward_test.cu" "${q4lite}/q4_loop4hc.cpp")
find_package(CUDAToolkit REQUIRED)
target_include_directories(loop4hc_forward_test PRIVATE "${engine_root}/include" "${engine_root}/src/ling32")
target_link_libraries(loop4hc_forward_test PRIVATE q4_loop4hc_bridge CUDA::cudart)

enable_testing()
add_test(NAME loop4hc_mode COMMAND loop4hc_mode_test)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME loop4hc_loader COMMAND "${Python3_EXECUTABLE}" -I "${q4tests}/loop4hc_loader_cases.py"
    "$<TARGET_FILE:loop4hc_loader_test>" "${LOOP4HC_WEIGHTS}" "${LOOP4HC_JSON}" "${LOOP4HC_SHA256}")
add_test(NAME loop4hc_workspace COMMAND loop4hc_workspace_test
    "${LOOP4HC_WEIGHTS}" "${LOOP4HC_JSON}" "${LOOP4HC_SHA256}" "${LOOP4HC_REFERENCE}")
add_test(NAME loop4hc_mixer COMMAND loop4hc_mixer_test
    "${LOOP4HC_WEIGHTS}" "${LOOP4HC_JSON}" "${LOOP4HC_SHA256}" "${LOOP4HC_REFERENCE}")
add_test(NAME loop4hc_forward COMMAND loop4hc_forward_test
    "${LOOP4HC_WEIGHTS}" "${LOOP4HC_REFERENCE}")
